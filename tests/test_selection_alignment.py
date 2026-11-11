import unittest
import warnings
import numpy as np
from harness.selection_alignment import pool_shifts, pool_classes, within_pool_score_gap, length_strata


class SelectionAlignmentTests(unittest.TestCase):
    def test_pure_and_equal_pools_zero(self):
        rng = np.random.default_rng([20261106, 6, 0])
        log_rho = rng.normal(size=(4, 7)) * 3
        correct = np.array([np.ones(7), np.zeros(7), np.ones(7), np.zeros(7)])
        log_rho[2] = 0.37
        log_rho[3] = -1.9
        out = pool_shifts(log_rho, {'correct': correct})
        self.assertEqual(out['correct'][0], 0.0)
        self.assertEqual(out['correct'][1], 0.0)
        mixed = np.tile(np.arange(7) % 2, (2, 1)).astype(float)
        log_rho = np.vstack([np.full(7, 0.37), np.full(7, -1.9)])
        out = pool_shifts(log_rho, {'correct': mixed})
        np.testing.assert_array_equal(out['correct'], 0.0)
        np.testing.assert_array_equal(out['selection_tv'], 0.0)
        out = pool_shifts(rng.normal(size=(3, 5)), {'correct': np.ones((3, 5))})
        np.testing.assert_array_equal(out['correct'], 0.0)

    def test_two_candidate_closed_form(self):
        log_rho = np.log([[0.4, 1.0]])
        correct = np.array([[0.0, 1.0]])
        out = pool_shifts(log_rho, {'correct': correct})
        self.assertAlmostEqual(out['correct'][0], 0.8 - 5 / 7, places=13)
        self.assertAlmostEqual(out['mh_correct'][0], 0.8, places=13)
        self.assertAlmostEqual(out['sir_correct'][0], 5 / 7, places=13)
        self.assertAlmostEqual(out['selection_tv'][0], 0.8 - 5 / 7, places=13)

    def test_aligned_shift_positive(self):
        rng = np.random.default_rng([20261106, 6])
        n, m = 2000, 9
        correct = rng.random((n, m)) < 0.5
        base = rng.normal(size=(n, m))
        aligned = pool_shifts(base + correct, {'correct': correct})['correct']
        self.assertGreater(aligned.mean(), 0)
        null = pool_shifts(rng.normal(size=(n, m)), {'correct': correct})['correct']
        se = null.std(ddof=1) / np.sqrt(n)
        self.assertLess(abs(null.mean()), 4 * se)

    def test_classes_and_gap(self):
        correct = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 1]])
        log_rho = np.array([[0.1, 0.2, 0.3], [1.0, 0.0, 3.0], [0.5, 0.5, 0.5]])
        np.testing.assert_array_equal(pool_classes(correct), [0, 1, 2])
        self.assertEqual(pool_classes(correct).dtype, np.int8)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            gap = within_pool_score_gap(log_rho, correct.astype(bool))
        self.assertTrue(np.isnan(gap[0]) and np.isnan(gap[2]))
        self.assertAlmostEqual(gap[1], 2.0 - 0.0)

    def test_strata_cover(self):
        rng = np.random.default_rng([20261106, 6, 1])
        length = rng.integers(10, 400, size=(300, 8)).astype(float)
        length += rng.normal(scale=40, size=(300, 1))
        strata = length_strata(length)
        self.assertEqual(set(np.unique(strata)), {0, 1, 2})
        counts = np.bincount(strata, minlength=3)
        self.assertTrue(np.all(np.abs(counts - 100) <= 15))
        med = np.median(length, axis=1)
        for k in range(2):
            self.assertLessEqual(med[strata == k].max(), med[strata == k + 1].min())

    def test_shape_and_finiteness_validation(self):
        with self.assertRaises(ValueError):
            pool_shifts(np.zeros((2, 3)), {'correct': np.zeros((2, 4))})
        with self.assertRaises(ValueError):
            pool_shifts(np.zeros((2, 3)), {'correct': np.zeros(3)})
        with self.assertRaises(ValueError):
            pool_shifts(np.array([[0.0, np.nan, 1.0]]), {'correct': np.ones((1, 3))})
        with self.assertRaises(ValueError):
            within_pool_score_gap(np.zeros((2, 3)), np.zeros((2, 4)))


if __name__ == '__main__':
    unittest.main()
