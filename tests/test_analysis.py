import unittest

import numpy as np

from fsk.analysis import ci, decomposition, ratio_ci, scores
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

    def test_ratio(self):
        r = ratio_ci([1, 1, 1, 1], [2, 2, 2, 2], bootstrap_counts(4, 500))
        self.assertAlmostEqual(r["estimate"], 0.5)


if __name__ == "__main__":
    unittest.main()
