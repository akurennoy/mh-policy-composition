import itertools
import unittest
import numpy as np
import experiment
from harness.module_chain import (
    level_log_q, level_log_w, level_log_target, build_module_problem,
    MHLevels, log_sir_level_law, level_divergences)


def _lse(x):
    return np.logaddexp.reduce(x)


class ModuleChainLawTests(unittest.TestCase):
    def test_two_class_illustration(self):
        lq, lw = level_log_q(1, 0.5), level_log_w(1, 0.4)
        mh_ref = [0.650000, 0.695000, 0.712550, 0.714272, 0.714286]
        sir_ref = [0.607143, 0.645833, 0.675415, 0.693639, 0.703658]
        mh = MHLevels(lq, lw)
        for M, m_ref, s_ref in zip((2, 3, 5, 9, 17), mh_ref, sir_ref):
            self.assertAlmostEqual(np.exp(mh.log_law(M))[0], m_ref, delta=1e-6)
            self.assertAlmostEqual(np.exp(log_sir_level_law(lq, lw, M))[0], s_ref, delta=1e-6)

    def test_mh_matches_full_state_exact(self):
        N, a, b = 3, 0.3, 0.3
        pb = build_module_problem(N, a, b, "early")
        order, lr, qs, rej = experiment.sorted_kernel_parts(pb)
        mh = MHLevels(level_log_q(N, a), level_log_w(N, b))
        lpt = level_log_target(N, a, b)
        for M in (2, 5, 17):
            mu = qs.copy()
            for _ in range(M - 1):
                mu = experiment.mh_step_sorted(mu, qs, lr, rej)
            full = np.empty(pb["S"])
            full[order] = mu
            agg = np.bincount(pb["bad_count"], weights=full, minlength=N + 1)
            lev = mh.log_law(M)
            np.testing.assert_allclose(agg, np.exp(lev), rtol=0, atol=1e-12)
            for K in range(N + 1):
                r = full[pb["bad_count"] == K] / pb["q"][pb["bad_count"] == K]
                self.assertLess((r.max() - r.min()) / r.mean(), 1e-10)
            kl_full = float(np.sum(full * (np.log(full) - pb["logpstar"])))
            tv_full = 0.5 * float(np.abs(full - pb["pstar"]).sum())
            d = level_divergences(lev, lpt)
            self.assertAlmostEqual(d["kl_method_to_target"], kl_full, delta=1e-10)
            self.assertAlmostEqual(d["tv"], tv_full, delta=1e-10)

    def test_sir_matches_exhaustive_enumeration(self):
        N, a, b = 2, 0.3, 0.3
        pb = build_module_problem(N, a, b, "early")
        q, w, bc = pb["q"], np.exp(pb["lrho"]), pb["bad_count"]
        for M in (2, 3, 4):
            tup = np.array(list(itertools.product(range(pb["S"]), repeat=M)))
            pt = np.prod(q[tup], axis=1)
            wt = w[tup]
            sel = pt[:, None] * wt / wt.sum(axis=1, keepdims=True)
            law = np.bincount(bc[tup].ravel(), weights=sel.ravel(), minlength=N + 1)
            ref = np.exp(log_sir_level_law(level_log_q(N, a), level_log_w(N, b), M))
            np.testing.assert_allclose(law, ref, rtol=0, atol=1e-10)

    def test_sir_monte_carlo_mid_size(self):
        N, a, b, M, n = 16, 0.5, 0.6, 9, 10 ** 6
        rng = np.random.default_rng([20261106, 2])
        K = rng.binomial(N, 1 - a, size=(n, M))
        cw = np.cumsum(b ** K, axis=1)
        j = (rng.random(n)[:, None] * cw[:, -1:] >= cw).sum(axis=1)
        freq = np.bincount(K[np.arange(n), j], minlength=N + 1) / n
        p = np.exp(log_sir_level_law(level_log_q(N, a), level_log_w(N, b), M))
        se = np.sqrt(p * (1 - p) / n)
        self.assertTrue(np.all(np.abs(freq - p) <= 5 * se), np.abs(freq - p) / se)

    def test_extreme_span_is_finite(self):
        N, a, b = 256, 0.1, 0.3
        lq, lw = level_log_q(N, a), level_log_w(N, b)
        live = level_log_target(N, a, b) > -700
        mh = MHLevels(lq, lw)
        for M in (2, 1025, 1048577):
            for law in (mh.log_law(M), log_sir_level_law(lq, lw, M)):
                self.assertTrue(np.all(np.isfinite(law[live])))
                self.assertAlmostEqual(_lse(law), 0.0, delta=1e-9)

    def test_controls(self):
        N = 16
        for a in (0.1, 0.5):
            lq, lw = level_log_q(N, a), level_log_w(N, 1.0)
            mh = MHLevels(lq, lw)
            for M in (1, 2, 9, 1025):
                for law in (mh.log_law(M), log_sir_level_law(lq, lw, M)):
                    np.testing.assert_array_equal(law, lq)
                    d = level_divergences(law, level_log_target(N, a, 1.0))
                    self.assertEqual(d, dict(kl_method_to_target=0.0, kl_target_to_method=0.0, tv=0.0))
        for N, a, b in ((1, 0.5, 0.4), (16, 0.3, 0.6), (256, 0.1, 0.3)):
            lq, lw = level_log_q(N, a), level_log_w(N, b)
            np.testing.assert_array_equal(MHLevels(lq, lw).log_law(1), lq)
            np.testing.assert_array_equal(log_sir_level_law(lq, lw, 1), lq)

    def test_divergence_zero_mass_conventions(self):
        with np.errstate(divide="ignore"):
            lmu = np.log([0.5, 0.5, 0.0])
        lp = np.log([0.25, 0.25, 0.5])
        d = level_divergences(lmu, lp)
        self.assertAlmostEqual(d["kl_method_to_target"], np.log(2), delta=1e-15)
        self.assertEqual(d["kl_target_to_method"], np.inf)
        self.assertAlmostEqual(d["tv"], 0.5, delta=1e-15)

    def test_mh_tv_nonincreasing(self):
        N, a, b = 64, 0.5, 0.3
        mh = MHLevels(level_log_q(N, a), level_log_w(N, b))
        lpt = level_log_target(N, a, b)
        Ms = [1] + [2 ** k + 1 for k in range(11)]
        tv = [level_divergences(mh.log_law(M), lpt)["tv"] for M in Ms]
        for prev, cur in zip(tv, tv[1:]):
            self.assertLessEqual(cur, prev)
        self.assertLess(tv[-1], tv[0])


if __name__ == "__main__":
    unittest.main()
