import unittest

import numpy as np
import torch

from fsk.quant import (bootstrap_counts, damage_spectrum, rank_share, ratio_samples, spearman,
                       words)


class SpectrumTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.X = torch.randn(200, 12, generator=g, dtype=torch.float64)
        self.X[:, 3] *= 20  # one heavy channel, as in real layer inputs

    def truth(self, E):
        return torch.linalg.svdvals(self.X @ E.T) ** 2

    def test_all_three_routes_give_the_svd_of_XEt(self):
        g = torch.Generator().manual_seed(1)
        for d_out in (5, 12, 30):  # E G E^T, either, G^1/2 E^T E G^1/2
            E = torch.randn(d_out, 12, generator=g, dtype=torch.float64)
            got = damage_spectrum(E, self.X.T @ self.X)
            want = self.truth(E)
            k = min(len(got), len(want))
            torch.testing.assert_close(got[:k], want[:k], rtol=1e-8, atol=1e-6)
            self.assertLess(float(got[k:].abs().sum()), 1e-6)

    def test_output_space_gram(self):
        E = torch.randn(7, 12, dtype=torch.float64)
        Y = self.X @ E.T
        torch.testing.assert_close(damage_spectrum(E, Y.T @ Y, gram_in_output=True), self.truth(E))

    def test_rank_share(self):
        s = torch.tensor([4.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(rank_share(s, 1), 0.4)
        self.assertAlmostEqual(rank_share(s, 4), 1.0)
        self.assertAlmostEqual(rank_share(s, 10), 1.0)


class StatsTest(unittest.TestCase):
    def test_bootstrap_counts(self):
        c = bootstrap_counts(50, resamples=200, seed=3)
        self.assertEqual(c.shape, (200, 50))
        self.assertTrue((c.sum(1) == 50).all())
        np.testing.assert_array_equal(c, bootstrap_counts(50, resamples=200, seed=3))

    def test_ratio_of_sums(self):
        counts = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
        num, den = np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0])
        np.testing.assert_allclose(ratio_samples(counts, num, den), [1.5, 1.5])
        both = ratio_samples(counts, np.stack([num, 2 * num], 1), den)
        np.testing.assert_allclose(both, [[1.5, 3.0], [1.5, 3.0]])

    def test_spearman_and_words(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertEqual(words("Сәлем, әлем! 4 айлық тышқандар — бар."), 6)


if __name__ == "__main__":
    unittest.main()
