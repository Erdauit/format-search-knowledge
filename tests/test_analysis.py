import unittest

import numpy as np

from fsk.analysis import (answer_stats, ci, decomposition, error_cause, error_causes, kl_rows, ratio_ci, regression_ci, scores,
                          seed_pair_deltas, tokens_per_word, two_level_ci)
from fsk.quant import bootstrap_counts


class AnalysisTest(unittest.TestCase):
    def test_decomposition_adds_up_to_the_error(self):
        s = {"free": 0.62, "cd": 0.58, "map": 0.66, "mbr": 0.70}
        self.assertAlmostEqual(sum(decomposition(s).values()), 1 - s["free"])

    def test_scores_average_over_seeds(self):
        runs = [{"free": {"a": {"score": 1.0}, "b": {"score": 0.5}}},
                {"free": {"a": {"score": 0.0}, "b": {"score": 0.5}}}]
        np.testing.assert_allclose(scores(runs, "free", ["a", "b"]), [0.5, 0.5])

    def test_interval_contains_the_mean(self):
        values = np.linspace(0, 1, 50)
        r = ci(values, bootstrap_counts(50, 2000))
        self.assertLess(r["ci95"][0], r["estimate"])
        self.assertGreater(r["ci95"][1], r["estimate"])

    def test_error_causes(self):
        self.assertEqual(error_cause("product", "unknown", "shoes"), "asserts a value the text does not state")
        self.assertEqual(error_cause("customer_request", "refund", "none"), "misses a value the text states")
        self.assertEqual(error_cause("product", "unknown", "clothes"), "outside the closed list")
        self.assertEqual(error_cause("problem_type", "damaged", "late"), "defect read as delay")
        self.assertEqual(error_cause("problem_type", "late", "damaged"), "delay read as defect")
        self.assertEqual(error_cause("language", "mixed", "kk"), "mixed vs one language")
        self.assertEqual(error_cause("language", "kk", "ru"), "kk vs ru")
        gold = {"a": {"product": "shoes", "problem_type": "late", "customer_request": "none", "language": "ru"}}
        runs = [{"free": {"a": {"answer": None}}},
                {"free": {"a": {"answer": dict(gold["a"], product="unknown")}}}]
        c = error_causes(runs, gold, ["a"])
        self.assertEqual(c["outside the closed list"], 2.0)          # 4 fields of the invalid answer, over 2 runs
        self.assertEqual(c["misses a value the text states"], 0.5)
        self.assertEqual(sum(c.values()), 2.5)

    def test_ratio(self):
        r = ratio_ci([1, 1, 1, 1], [2, 2, 2, 2], bootstrap_counts(4, 500))
        self.assertAlmostEqual(r["estimate"], 0.5)


    def test_tokens_per_word_divides_tokens_by_word_count(self):
        def tokenizer(text, add_special_tokens=False):
            return {"input_ids": list(range(6))}

        self.assertEqual(tokens_per_word(tokenizer, "Заказала чайник, сынық келді."), 6 / 4)


class ExploratoryTest(unittest.TestCase):
    FIELDS = ("product", "language")
    ANSWERS = [{"product": p, "language": l} for p in ("phone", "laptop") for l in ("kk", "ru")]

    def runs(self, scores_by_seed):
        return [{"free": {i: {"score": s} for i, s in enumerate(seed)}} for seed in scores_by_seed]

    def test_seed_pairs_and_two_level_interval(self):
        a = self.runs([[1, 1, 0, 1], [1, 0, 1, 1]])
        b = self.runs([[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]])
        pairs = seed_pair_deltas(a, b, "free", range(4))
        self.assertEqual(pairs.shape, (3, 2))
        self.assertAlmostEqual(pairs[0, 0], 0.75 - 0.25)
        r = two_level_ci(a, b, "free", list(range(4)), resamples=500)
        self.assertAlmostEqual(r["estimate"], 0.75 - 0.25)
        self.assertLessEqual(r["ci95"][0], r["estimate"])
        self.assertGreaterEqual(r["ci95"][1], r["estimate"])

    def test_answer_stats_ranks_the_gold_answer(self):
        logp = np.log([[0.1, 0.2, 0.3, 0.4]])
        gold = [{"product": "laptop", "language": "kk"}]     # the third answer, q = 0.3
        s = answer_stats(logp, gold, self.ANSWERS, self.FIELDS, ks=(1, 2))
        self.assertEqual(s["gold_rank"][0], 2)
        self.assertAlmostEqual(s["gold_q"][0], 0.3)
        self.assertAlmostEqual(s["max_q"][0], 0.4)
        self.assertAlmostEqual(s["oracle_top1"][0], 0.5)      # laptop/ru: product right, language wrong
        self.assertAlmostEqual(s["oracle_top2"][0], 1.0)
        self.assertAlmostEqual(s["mbr_confidence"][0], (0.7 + 0.6) / 2)

    def test_kl_is_zero_for_equal_rows_and_positive_otherwise(self):
        a = np.log([[0.25, 0.25, 0.25, 0.25], [0.7, 0.1, 0.1, 0.1]])
        b = np.log([[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]])
        kl = kl_rows(a, b)
        self.assertAlmostEqual(kl[0], 0.0)
        self.assertGreater(kl[1], 0.0)

    def test_control_removes_a_confounded_slope(self):
        rng = np.random.default_rng(0)
        group = np.repeat([0.0, 1.0], 100)
        x = 2 + 1.5 * group + rng.normal(0, 0.3, 200)          # x tracks the group
        y = 0.6 - 0.2 * group + rng.normal(0, 0.05, 200)       # y depends only on the group
        self.assertLess(regression_ci(y, x, resamples=300)["estimate"], -0.05)
        controlled = regression_ci(y, x, controls=[group], resamples=300)
        self.assertLess(controlled["ci95"][0], 0)
        self.assertGreater(controlled["ci95"][1], 0)


if __name__ == "__main__":
    unittest.main()
