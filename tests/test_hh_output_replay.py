import unittest

import numpy as np

from scripts.output_evaluation.hh_replay import bootstrap_means, replay_group, sir_weights


class HHReplayTests(unittest.TestCase):
    def pool(self):
        rows = []
        for index in range(17):
            rows.append(dict(
                proposal=index,
                token_ids=list(range(index + 1)),
                text=f"response {index}",
                termination="eos",
                log_rho=float(index),
                acceptance_uniform=None if index == 0 else .5,
                rollout_id=f"pool:{index}",
            ))
        return rows

    def test_sir_is_stable(self):
        np.testing.assert_allclose(sir_weights([9000, 9000]), [.5, .5])
        np.testing.assert_allclose(sir_weights([-10000, 10000]), [0, 1])
        with self.assertRaises(ValueError):
            sir_weights([float("nan")])

    def test_m1_cost_and_weighted_reward(self):
        rows = self.pool()
        helpfulness = np.arange(17, dtype=float)
        harmlessness = 2 * np.arange(17, dtype=float)
        output, indices, diagnostics = replay_group(
            rows, helpfulness, harmlessness, np.zeros(17, dtype=bool), .25)
        for method in range(3):
            np.testing.assert_array_equal(output[0, method], output[0, 0])
        self.assertEqual(indices[-1, 0], 16)
        self.assertEqual(output[-1, 1, 8], 153)
        self.assertEqual(output[-1, 0, 8], 1)
        self.assertEqual(output[-1, 1, 2], .25 * 16 + .75 * 32)
        self.assertTrue(np.all(diagnostics[:, 0] >= 1))

    def test_incomplete_pool_is_rejected(self):
        rows = self.pool()[:-1]
        with self.assertRaises(ValueError):
            replay_group(rows, np.zeros(16), np.zeros(16), np.zeros(16, dtype=bool), .5)

    def test_prompt_bootstrap_is_paired_and_repeatable(self):
        values = np.arange(12., dtype=float).reshape(4, 3)
        paired = np.stack([values, values + 3], axis=1)
        first = bootstrap_means(paired, 100)
        np.testing.assert_allclose(first[:, 1] - first[:, 0], 3)
        np.testing.assert_array_equal(first, bootstrap_means(paired, 100))

if __name__ == "__main__":
    unittest.main()
