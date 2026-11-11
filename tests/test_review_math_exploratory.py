import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('review_math_exploratory',
                                              ROOT / 'paper-decoding/scripts/review_math_exploratory.py')
rx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rx)


class SpearmanTest(unittest.TestCase):
    def test_ties_get_average_ranks(self):
        got = rx.spearman_rows(np.array([[1., 2., 3., 4.]]), np.array([[0., 0., 1., 1.]]))
        np.testing.assert_allclose(got, [2 / np.sqrt(5)])

    def test_invariant_to_proposal_order_with_binary_metric(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(1, 64)), (rng.random((1, 64)) < 0.5).astype(float)
        perm = rng.permutation(64)
        np.testing.assert_allclose(rx.spearman_rows(a, b), rx.spearman_rows(a[:, perm], b[:, perm]))

    def test_constant_row_is_nan(self):
        self.assertTrue(np.isnan(rx.spearman_rows(np.array([[1., 2., 3.]]), np.ones((1, 3))))[0])


class FixedStartLawTest(unittest.TestCase):
    def test_start_order_average_is_the_integrated_law(self):
        import itertools
        from harness.paired_objective import selection_probabilities
        lr = np.random.default_rng(1).normal(size=(6, 4)) * 2
        avg = np.mean([rx.fixed_start_law(lr[:, p])[:, np.argsort(p)] for p in itertools.permutations(range(4))], 0)
        np.testing.assert_allclose(avg, selection_probabilities(lr, 'mh'), atol=1e-12)

    def test_two_candidates(self):
        np.testing.assert_allclose(rx.fixed_start_law(np.log([[2., 1.]])), [[0.5, 0.5]])


if __name__ == '__main__':
    unittest.main()
