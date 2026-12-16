import tempfile
import unittest
from pathlib import Path

from fsk.annotation import (
    ALTERNATIVES, CALIBRATION, COLUMNS, MAIN, STAGE, adjudication_rows, agreement, annotator_rows,
    cohen_kappa, final_labels, merged, pick_calibration, read_annotations, rules_lines,
    write_annotation_file,
)
from fsk.data import read_table, split_by_group, write_xlsx

KEPT = {"keep": "yes", "language": "ru", "main_language": "", "product": "shoes",
        "problem_type": "wrong_item", "customer_request": "replacement", "ambiguous": "false", "notes": ""}


def candidates(n):
    return [{"key": f"k_{i:03d}", "text": f"жалоба {i}", "lang_hint": "kk?" if i % 4 == 0 else "ru?"}
            for i in range(n)]


class FilesTest(unittest.TestCase):
    def test_calibration_keeps_the_language_mix(self):
        rows = candidates(100)
        keys = pick_calibration(rows, 20, seed=1)
        self.assertEqual(len(set(keys)), 20)
        hints = {r["key"]: r["lang_hint"] for r in rows}
        self.assertEqual(sum(hints[k] == "kk?" for k in keys), 5)
        self.assertEqual(keys, pick_calibration(rows, 20, seed=1))

    def test_same_calibration_first_then_own_order(self):
        rows = candidates(50)
        calibration = pick_calibration(rows, 10, seed=1)
        a, b = annotator_rows(rows, calibration, 1), annotator_rows(rows, calibration, 2)
        self.assertEqual([r["key"] for r in a[:10]], calibration)
        self.assertEqual([r["key"] for r in b[:10]], calibration)
        self.assertEqual({r[STAGE] for r in a[:10]}, {CALIBRATION})
        self.assertEqual({r[STAGE] for r in a[10:]}, {MAIN})
        self.assertEqual(sorted(r["key"] for r in a), sorted(r["key"] for r in b))
        self.assertNotEqual([r["key"] for r in a[10:]], [r["key"] for r in b[10:]])

    def test_file_has_only_text_and_empty_labels(self):
        rows = [dict(r, language="kk", notes="скрининг") for r in candidates(5)]
        out = annotator_rows(rows, ["k_001"], 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "annotator_1.xlsx"
            write_annotation_file(path, out, rules_lines("# Правила\n- [один](x.md) пункт"))
            back = read_table(path)
            self.assertEqual(list(back[0]), COLUMNS)
            self.assertEqual({k for r in back for k, v in r.items() if v}, {STAGE, "text", "key"})
            from openpyxl import load_workbook
            workbook = load_workbook(path)
            self.assertEqual(workbook.sheetnames, ["Разметка", "Правила"])
            self.assertEqual(workbook["Правила"]["A2"].value, "• один пункт")

    def test_read_skips_unlabeled_rows(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "annotator_1.xlsx"
            write_xlsx(path, [dict(KEPT, key="k_1"), {"key": "k_2"}], COLUMNS)
            self.assertEqual(list(read_annotations([path])["annotator_1"]), ["k_1"])


class AgreementTest(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(cohen_kappa(list("aabb"), list("aabb")), 1.0)
        self.assertAlmostEqual(cohen_kappa(list("abab"), list("baba")), -1.0)
        # observed 0.75, expected 0.5
        self.assertAlmostEqual(cohen_kappa(list("aabb"), list("aaba")), 0.5)
        self.assertIsNone(cohen_kappa(list("aaa"), list("aaa")))
        self.assertIsNone(cohen_kappa([], []))

    def test_fields_compared_only_where_they_apply(self):
        a = {"k1": dict(KEPT), "k2": dict(KEPT, keep="no"), "k3": dict(KEPT, language="mixed", main_language="kk")}
        b = {"k1": dict(KEPT, product="clothing"), "k2": dict(KEPT), "k3": dict(KEPT, language="mixed", main_language="ru")}
        table = {field: (n, share) for _, field, n, share, _ in agreement({"a": a, "b": b}, ["k1", "k2", "k3"])}
        self.assertEqual(table["keep"], (3, 2 / 3))
        self.assertEqual(table["product"], (2, 0.5))      # k2 is not kept by both
        self.assertEqual(table["main_language"], (1, 0.0))  # only k3 is mixed for both


class AdjudicationTest(unittest.TestCase):
    def test_agreed_labels(self):
        labels, disputed = merged([dict(KEPT), dict(KEPT, notes="размер")])
        self.assertFalse(disputed)
        self.assertEqual(labels, dict(KEPT, notes="размер"))

    def test_dispute_shows_values_without_names(self):
        labels, disputed = merged([dict(KEPT, product="shoes"), dict(KEPT, product="clothing")])
        self.assertTrue(disputed)
        self.assertEqual(labels["product"], "clothing" + ALTERNATIVES + "shoes")
        self.assertEqual(labels["ambiguous"], "true")

    def test_everyone_sets_aside(self):
        labels, disputed = merged([dict(KEPT, keep="no"), {"keep": "no"}])
        self.assertFalse(disputed)
        self.assertEqual((labels["keep"], labels["product"], labels["ambiguous"]), ("no", "", ""))

    def test_sheet_keeps_earlier_decisions(self):
        annotations = {"a": {"k1": dict(KEPT), "k2": dict(KEPT)},
                       "b": {"k1": dict(KEPT), "k2": dict(KEPT, problem_type="late")}}
        rows = adjudication_rows(annotations, {"k2": "текст"})
        self.assertEqual([r["key"] for r in rows], ["k2"])
        self.assertEqual((rows[0]["problem_type"], rows[0]["problem_type?"]), ("", "late | wrong_item"))
        again = adjudication_rows(annotations, {}, previous={"k2": {"problem_type": "late"}})
        self.assertEqual(again[0]["problem_type"], "late")

    def test_final_labels_need_every_dispute_settled(self):
        annotations = {"a": {"k1": dict(KEPT), "k2": dict(KEPT), "k3": dict(KEPT)},
                       "b": {"k1": dict(KEPT), "k2": dict(KEPT, problem_type="late")}}
        labels, problems = final_labels(annotations, {})
        self.assertEqual(list(labels), ["k1"])  # k3 has one annotator only
        self.assertEqual(len(problems), 1)
        settled = {"k2": dict(KEPT, problem_type="late", ambiguous="true")}
        labels, problems = final_labels(annotations, settled)
        self.assertEqual(problems, [])
        self.assertEqual(labels["k2"]["problem_type"], "late")

    def test_final_labels_are_validated(self):
        annotations = {"a": {"k1": dict(KEPT, product="")}, "b": {"k1": dict(KEPT, product="")}}
        labels, problems = final_labels(annotations, {})
        self.assertEqual(labels, {})
        self.assertIn("product", problems[0])


class CalibrationSplitTest(unittest.TestCase):
    def test_calibration_groups_go_to_validation(self):
        rows = [{"key": f"k{i}", "author_group": f"g{i // 2}", "language": "ru"} for i in range(40)]
        for seed in range(5):
            test, val = split_by_group(rows, 10, seed=seed, forced_val=["k7", "k30"])
            self.assertTrue({"k6", "k7", "k30", "k31"} <= {r["key"] for r in val})
            self.assertFalse({r["author_group"] for r in test} & {r["author_group"] for r in val})


if __name__ == "__main__":
    unittest.main()
