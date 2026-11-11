import sys
import unittest
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R / "scripts")]
import exp55_matched_compute as exp55
from harness.module_chain import build_module_problem
from harness.smc_trace import draw_smc_traced


class SmcTraceTests(unittest.TestCase):
    def test_identical_to_exp55(self):
        for adaptive in (False, True):
            for order in ("early", "delayed"):
                pb = build_module_problem(3, 0.5, 0.3, order)
                ref = exp55.draw_smc(pb, 2000, 9, np.random.default_rng(7), adaptive=adaptive)
                got, diag = draw_smc_traced(pb, 2000, 9, np.random.default_rng(7), adaptive=adaptive)
                np.testing.assert_array_equal(got, ref)
                for k in ("ess", "resampled", "log_increment"):
                    self.assertEqual(diag[k].shape, (pb["T"],))

    def test_rng_state_matches_exp55(self):
        pb = build_module_problem(3, 0.5, 0.3, "early")
        for adaptive in (False, True):
            r1, r2 = np.random.default_rng(11), np.random.default_rng(11)
            exp55.draw_smc(pb, 300, 9, r1, adaptive=adaptive)
            draw_smc_traced(pb, 300, 9, r2, adaptive=adaptive)
            self.assertEqual(r1.random(), r2.random())

    def test_delayed_order_has_no_early_signal(self):
        N, P = 3, 9
        pb = build_module_problem(N, 0.5, 0.3, "delayed")
        _, d = draw_smc_traced(pb, 500, P, np.random.default_rng(3), adaptive=True)
        np.testing.assert_allclose(d["log_increment"][:N], 0.0, atol=1e-12)
        np.testing.assert_allclose(np.log(d["ess"][:N] / P), 0.0, atol=1e-12)
        np.testing.assert_array_equal(d["resampled"][:N], 0.0)

    def test_early_order_loses_weight_before_the_end(self):
        pb = build_module_problem(3, 0.5, 0.3, "early")
        _, d = draw_smc_traced(pb, 500, 9, np.random.default_rng(3), adaptive=False)
        self.assertLess(d["log_increment"][1], -1e-3)
        np.testing.assert_array_equal(d["resampled"][:-1], 1.0)
        self.assertEqual(d["resampled"][-1], 0.0)

    def test_ancestors_bounds(self):
        P = 9
        pb = build_module_problem(3, 0.5, 0.3, "early")
        for adaptive in (False, True):
            _, d = draw_smc_traced(pb, 500, P, np.random.default_rng(5), adaptive=adaptive)
            self.assertGreaterEqual(d["unique_ancestors"], 1.0)
            self.assertLessEqual(d["unique_ancestors"], P)
        pb1 = build_module_problem(3, 0.5, 1.0, "early")
        _, d = draw_smc_traced(pb1, 200, P, np.random.default_rng(5), adaptive=True)
        np.testing.assert_array_equal(d["resampled"], 0.0)
        self.assertEqual(d["unique_ancestors"], P)


if __name__ == "__main__":
    unittest.main()
