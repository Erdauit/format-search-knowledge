import datetime
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from fsk.data import (
    author_group, cell_text, jaccard, label_errors, language_hint, near_duplicates,
    read_csv, read_table, redact, salted_sha256, shingles, split_by_group, write_csv, write_xlsx,
)


class RedactTest(unittest.TestCase):
    def test_phone_formats(self):
        for phone in ["+7 701 234 56 78", "87012345678", "8 (701) 234-56-78", "+77012345678", "8-701-234-56-78"]:
            text, found = redact(f"звоните {phone} пожалуйста")
            self.assertEqual(text, "звоните [PHONE] пожалуйста", phone)
            self.assertEqual(found, ["[PHONE]"])

    def test_order_and_tracking_numbers(self):
        self.assertEqual(redact("заказ 123456789 не пришел")[0], "заказ [ORDER_ID] не пришел")
        self.assertEqual(redact("трек RB123456789KZ")[0], "трек [ORDER_ID]")

    def test_card(self):
        self.assertEqual(redact("на карту 4400 4301 2345 6789")[0], "на карту [CARD]")

    def test_links_emails_mentions(self):
        text, found = redact("пишите @shop_support или a.b@mail.kz, см. https://kaspi.kz/x?y=1")
        self.assertEqual(text, "пишите [NAME] или [EMAIL], см. [URL]")
        self.assertEqual(set(found), {"[NAME]", "[EMAIL]", "[URL]"})

    def test_company_handles_kept(self):
        text, found = redact("@qazpost посылка где? @kaspi.kz тоже молчит. Спасибо @aru.shop_88.")
        self.assertEqual(text, "@qazpost посылка где? @kaspi.kz тоже молчит. Спасибо [NAME].")
        self.assertEqual(found, ["[NAME]"])
        self.assertEqual(redact("@Wildberries_KZ верните деньги"), ("@Wildberries_KZ верните деньги", []))

    def test_short_numbers_kept(self):
        text = "заказывала 38 размер, пришел 40, жду уже 12 дней, цена 15 000 тг"
        self.assertEqual(redact(text), (text, []))


class LanguageHintTest(unittest.TestCase):
    def test_hints(self):
        self.assertEqual(language_hint("Пришел не тот размер, верните деньги"), "ru?")
        self.assertEqual(language_hint("Тапсырыс әлі келмеді, қашан жеткізесіздер?"), "kk?")
        self.assertEqual(language_hint("Заказ әлі келмеді, где мой заказ вообще?"), "mixed?")


class HashTest(unittest.TestCase):
    def test_author_group(self):
        self.assertEqual(author_group(" Aigerim ", "s1"), author_group("aigerim", "s1"))
        self.assertNotEqual(author_group("aigerim", "s1"), author_group("aigerim", "s2"))
        self.assertRegex(author_group("x", "s"), r"^g_[0-9a-f]{12}$")

    def test_salted_hash(self):
        self.assertNotEqual(salted_sha256("text", "a"), salted_sha256("text", "b"))
        self.assertRegex(salted_sha256("text", "a"), r"^[0-9a-f]{64}$")


class DuplicateTest(unittest.TestCase):
    def test_ignores_case_and_punctuation(self):
        a = "Пришел не тот размер! Верните деньги."
        b = "пришел не тот размер, верните деньги"
        self.assertEqual(jaccard(shingles(a), shingles(b)), 1.0)
        self.assertEqual([p[:2] for p in near_duplicates([a, "Совсем другой текст про доставку", b])], [(0, 2)])

    def test_across_lists(self):
        pairs = near_duplicates(["one complaint text here"], ["other", "One complaint text here!"])
        self.assertEqual([p[:2] for p in pairs], [(0, 1)])

    def test_edited_repost(self):
        long = ("Прошу объяснить, почему моя посылка уже неделю лежит в сортировочном центре. "
                "По телефону сказали, что много заказов. Тогда зачем экспресс-доставка?")
        short = "Прошу объяснить, почему моя посылка уже неделю лежит в сортировочном центре."
        self.assertLess(jaccard(shingles(long), shingles(short)), 0.7)
        self.assertEqual([p[:2] for p in near_duplicates([long, short])], [(0, 1)])

    def test_short_text_inside_long_one_is_not_a_duplicate(self):
        self.assertEqual(near_duplicates(["Potato.", "Potato на казахском — картоп, а не что-то другое"]), [])


VALID = {
    "text": "Пришел не тот размер", "language": "ru", "main_language": "", "product": "shoes",
    "problem_type": "wrong_item", "customer_request": "replacement", "ambiguous": "false",
}


class LabelErrorsTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(label_errors(VALID), [])

    def test_invalid(self):
        cases = [
            {"product": "sneakers"},
            {"language": "mixed"},
            {"main_language": "kk"},
            {"ambiguous": "yes"},
            {"text": "  "},
        ]
        for change in cases:
            self.assertEqual(len(label_errors({**VALID, **change})), 1, change)
        self.assertEqual(label_errors({**VALID, "language": "mixed", "main_language": "kk"}), [])


class SplitTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(1)
        self.rows = []
        for g in range(120):
            for _ in range(rng.choice([1, 1, 1, 2, 3])):
                self.rows.append({"author_group": f"g{g}", "language": rng.choice(["kk", "ru", "ru", "mixed"])})

    def test_groups_do_not_cross(self):
        test, val = split_by_group(self.rows, 40, seed=7)
        self.assertEqual(len(test) + len(val), len(self.rows))
        self.assertFalse({r["author_group"] for r in test} & {r["author_group"] for r in val})

    def test_validation_follows_targets(self):
        test, val = split_by_group(self.rows, 40, seed=7)
        totals = Counter(r["language"] for r in self.rows)
        in_val = Counter(r["language"] for r in val)
        for lang, n in totals.items():
            target = round(40 * n / len(self.rows))
            self.assertLessEqual(in_val[lang], target)
            self.assertGreaterEqual(in_val[lang], target - 3)

    def test_deterministic(self):
        self.assertEqual(split_by_group(self.rows, 40, seed=7), split_by_group(self.rows, 40, seed=7))


class TableTest(unittest.TestCase):
    def test_csv_round_trip(self):
        rows = [{"a": "текст, с запятой", "b": "строка 1\nстрока 2"}, {"a": "әғқ", "b": ""}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.csv"
            write_csv(path, rows, ["a", "b"])
            self.assertEqual(read_csv(path), rows)
            self.assertFalse(path.read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_semicolon_csv_with_bom(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.csv"
            path.write_bytes("﻿a;b\nтекст, с запятой;2\n".encode("utf-8"))
            self.assertEqual(read_csv(path), [{"a": "текст, с запятой", "b": "2"}])

    def test_xlsx_round_trip(self):
        rows = [
            {"text": "=( опять сломан", "n": "", "lang": "kk"},
            {"text": "бірінші жол\nекінші жол", "n": "5", "lang": "ru"},
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.xlsx"
            write_xlsx(path, rows, ["text", "n", "lang"], choices={"lang": ["kk", "ru"]},
                       hide=lambda row: row["lang"] == "ru")
            self.assertEqual(read_table(path), rows)  # hidden rows are still read
            from openpyxl import load_workbook
            sheet = load_workbook(path).active
            self.assertEqual([sheet.row_dimensions[n].hidden for n in (2, 3)], [False, True])

    def test_cell_text(self):
        self.assertEqual(cell_text(datetime.datetime(2026, 12, 16, 10, 0)), "2026-12-16")
        self.assertEqual(cell_text(True), "true")
        self.assertEqual(cell_text(5.0), "5")
        self.assertEqual(cell_text(None), "")


if __name__ == "__main__":
    unittest.main()
