import math
import unittest
import numpy as np
from harness.module_chain import (
    label_bias, level_log_q, level_log_w, level_log_target, build_module_problem)


def _tokens(s, T):
    return [(s >> (T - 1 - k)) & 1 for k in range(T)]


class ModuleChainTests(unittest.TestCase):
    def test_label_bias_roundtrip(self):
        for b in (0.3, 0.6, 0.9, 1.0):
            t = label_bias(b)
            self.assertAlmostEqual(2 * math.sqrt(t * (1 - t)), b, delta=1e-14)
        self.assertEqual(label_bias(1.0), 0.5)

    def test_local_normalisers(self):
        for order in ("early", "delayed"):
            pb = build_module_problem(3, 0.3, 0.6, order)
            np.testing.assert_allclose(np.exp(pb["lrho"]), 0.6 ** pb["bad_count"], atol=1e-12, rtol=1e-12)

    def test_level_laws_match_enumeration(self):
        N, a, b = 4, 0.1, 0.3
        for order in ("early", "delayed"):
            pb = build_module_problem(N, a, b, order)
            kq = np.bincount(pb["bad_count"], weights=pb["q"], minlength=N + 1)
            kp = np.bincount(pb["bad_count"], weights=pb["pstar"], minlength=N + 1)
            np.testing.assert_allclose(kq, np.exp(level_log_q(N, a)), atol=1e-13)
            np.testing.assert_allclose(kp, np.exp(level_log_target(N, a, b)), atol=1e-13)
            self.assertAlmostEqual(pb["q"].sum(), 1.0, delta=1e-12)
            self.assertAlmostEqual(pb["pstar"].sum(), 1.0, delta=1e-12)
        np.testing.assert_allclose(level_log_w(N, b), np.arange(N + 1) * math.log(b))

    def test_delayed_label_conditions_on_its_branch(self):
        N = 3
        pb = build_module_problem(N, 0.3, 0.6, "delayed")
        off, z = pb["offsets"], pb["logzloc"]
        lb = math.log(0.6)

        def zat(tokens):
            p = 0
            for tok in tokens:
                p = p * 2 + tok
            return z[off[len(tokens)] + p]

        for l0 in (0, 1):
            self.assertAlmostEqual(zat([0, 1, 0]), 0.0, delta=1e-14)
            self.assertAlmostEqual(zat([0, 1, 0, l0]), lb, delta=1e-14)
            self.assertAlmostEqual(zat([0, 1, 0, l0, 0]), 0.0, delta=1e-14)
            self.assertAlmostEqual(zat([1, 0, 0]), lb, delta=1e-14)
            self.assertAlmostEqual(zat([1, 0, 0, l0]), 0.0, delta=1e-14)
            self.assertAlmostEqual(zat([1, 0, 0, l0, 1]), 0.0, delta=1e-14)

    def test_orders_are_coordinate_permutations(self):
        N, a, b = 3, 0.3, 0.6
        T = 2 * N
        e = build_module_problem(N, a, b, "early")
        d = build_module_problem(N, a, b, "delayed")
        mapped = np.zeros(e["S"], dtype=np.int64)
        for s in range(e["S"]):
            tok = _tokens(s, T)
            new = [tok[2 * j] for j in range(N)] + [tok[2 * j + 1] for j in range(N)]
            mapped[s] = int("".join(map(str, new)), 2)
        for key in ("q", "lrho", "pstar", "branch_cell"):
            np.testing.assert_allclose(d[key][mapped], e[key], atol=1e-13)

    def test_equal_policy_control(self):
        for order in ("early", "delayed"):
            pb = build_module_problem(3, 0.3, 1.0, order)
            np.testing.assert_allclose(pb["lrho"], 0.0, atol=1e-14)
            np.testing.assert_allclose(pb["pstar"], pb["q"], atol=1e-14)

    def test_padding_is_neutral(self):
        N, a, b, pad = 2, 0.3, 0.6, 3
        for order in ("early", "delayed"):
            base = build_module_problem(N, a, b, order)
            pb = build_module_problem(N, a, b, order, pad=pad)
            for key in ("q", "pstar"):
                got = np.bincount(pb["bad_count"], weights=pb[key], minlength=N + 1)
                ref = np.bincount(base["bad_count"], weights=base[key], minlength=N + 1)
                np.testing.assert_allclose(got, ref, atol=1e-13)
            padded = (np.arange(pb["S"]) % 2 ** pad) != 0
            self.assertTrue(np.all(pb["q"][padded] == 0))

    def test_size_guard(self):
        with self.assertRaises(ValueError):
            build_module_problem(9, 0.5, 0.5, "early")


if __name__ == "__main__":
    unittest.main()
