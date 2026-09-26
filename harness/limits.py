"""Reward-gain vs KL estimators for EXP53.

Three families of estimator, all consumed by `scripts/exp53_figure.py`:

1. `tilt_frontier` — the information-theoretic limit of Monteiro Paes et al.,
   "Theoretical Limits of Language Model Alignment" (arXiv:2605.07105), Def. 1
   and Def. 2.  From n iid samples of pi_ref for one prompt, the optimally
   aligned policy pi_{r,lam} propto pi_ref * exp(r/lam) has

       Delta(r, r') = Cov_pi_ref(r', e^{r/lam}) / E_pi_ref[e^{r/lam}]
       KL(pi_{r,lam} || pi_ref) = (mu_r + Delta(r, r)) / lam - log Z_r

   which are both plain self-normalised importance-sampling functionals of the
   tilt weights v_i = exp(r_i/lam).  Sweeping lam traces the frontier.  `r` is
   the reward we align to (here the *weighted combination* sum_i w_i R_i) and
   `r'` the reward we measure (here one R_j per figure column) — the Delta(r, r')
   generality of Thm. 2 is exactly what the per-reward columns need.

2. `bon_curve` — best-of-N against the same weighted combination.  KL uses the
   Beirami et al. (2025) result KL(BoN || pi_ref) = log N - (N-1)/N; the reward
   gain is the exact without-replacement order-statistic estimator over the
   pool (see `bon_reward`).

3. `chain_kl` — KL(pi_k || pi_ref) for the k-step independence-MH chain, i.e.
   MH-MOD at finite k.  This one is new here, so the derivation is worth
   recording:

   The MH acceptance ratio min(1, rho'/rho) depends on a proposal y only
   through rho(y).  Proposals are iid q.  Hence, conditional on rho, the chain
   never touches the within-level law q(.|rho), and the k-step marginal
   factorises as

       pi_k(y) = q(y) * m_k(rho(y)) / nu(rho(y)),

   with nu the law of rho under q and m_k its k-step law under the chain.  So

       KL(pi_k || pi_ref) = E_{pi_k}[log q - log pi_ref] + KL(m_k || nu),

   and both terms are computable from a recorded rollout pool: permutation-
   averaging the chain over orderings of the pool gives alpha_i^(k) = P(state
   after k steps is pool member i), which is the plug-in for m_k/nu at pool
   resolution R (nu -> uniform 1/R).  That gives `chain_kl` below.

   Two sanity properties, both asserted in `_selftest`:
     * k = 0 (the init is itself a uniformly-random pool member under
       permutation averaging) gives alpha = 1/R and reduces to the plain
       KL(q || pi_ref) = E_q[log q - log pi_ref];
     * k -> infinity gives alpha_i = rho_i / sum(rho), and the expression
       collapses to the SNIS estimator this project already uses elsewhere,
       E_{p*}[log ptilde - log pi_ref] - log E_q[rho].
   So the finite-k estimator interpolates between the two endpoints the rest
   of the codebase already reports, and adds nothing new at either end.

   Caveat (recorded, not hidden): the KL(m_k || nu) term is a finite-pool
   plug-in and is upward-biased at small pool size R, exactly as the k->inf
   SNIS KL already used in EXP52 is.  `chain_kl_pool_sensitivity` measures the
   bias by subsampling the pool.

All functions are pure numpy and take per-prompt arrays; prompt aggregation is
the caller's job (EXP53 averages both axes over prompts, paired-bootstrapped).
"""
import numpy as np

__all__ = [
    "tilt_frontier", "bon_reward", "bon_curve", "perm_average_alpha",
    "chain_kl", "chain_reward", "chain_kl_pool_sensitivity", "greedy_kl",
]


# --------------------------------------------------------------------------
# 1. Theoretical limit (Monteiro Paes et al., Def. 1 / Def. 2)
# --------------------------------------------------------------------------

def _tilt_weights(r, lam):
    """Self-normalised exp(r/lam), computed in log space."""
    s = r / lam
    s = s - s.max()
    v = np.exp(s)
    return v / v.sum()


def tilt_frontier(r_align, r_measure, lams):
    """Theoretical KL-reward frontier for one prompt.

    r_align   : (n,) reward we align to (the weighted combination)
    r_measure : (n, J) rewards we measure (one column per reward)
    lams      : (L,) KL penalties to sweep

    Returns (kl, gain, ess, top10) with kl (L,), gain (L, J), ess (L,),
    top10 (L,).  gain[l, j]
    is Delta(r_align, r_measure[:, j]) at lams[l]; kl[l] is the matching
    KL(pi_{r,lam} || pi_ref).  Note kl depends only on r_align, so within a
    figure row every column shares an x-axis — that is a property of the
    estimator, not a plotting shortcut.

    Both estimators are self-normalised importance sampling against a target
    that recedes from pi_ref as lam shrinks, so they degrade exactly where the
    frontier is most interesting — the "converge slowly for smaller lam"
    limitation the source paper records.

    TWO diagnostics are returned because ESS alone is dangerously optimistic
    here, and EXP53 learned that the hard way (see EXP53-RESULTS.md):

      ess   = 1/sum(vtilde^2), the usual effective sample size.
      top10 = share of the tilt total carried by its 10 largest weights.

    ESS is computed from the drawn sample, so it cannot see mass the proposal
    never visited: on this pool it read a comfortable 4% (1408 of 32768) at
    lam=1 while the estimate was in fact biased low by ~4 nats. `top10` tests
    tail domination directly and is the criterion callers should truncate on.
    On the EXP53 pool the two disagree sharply about reach: ESS>=20 admits
    6.8-7.0 nats, top10<=0.2 admits only 2.8-3.0.
    """
    r_align = np.asarray(r_align, dtype=np.float64)
    r_measure = np.atleast_2d(np.asarray(r_measure, dtype=np.float64))
    if r_measure.shape[0] != r_align.shape[0]:
        r_measure = r_measure.T
    n = r_align.shape[0]
    mu_measure = r_measure.mean(axis=0)
    mu_align = r_align.mean()

    kl = np.empty(len(lams))
    ess = np.empty(len(lams))
    top10 = np.empty(len(lams))
    gain = np.empty((len(lams), r_measure.shape[1]))
    for l, lam in enumerate(lams):
        vt = _tilt_weights(r_align, lam)              # normalised tilt weights
        # Delta(r, r') = E_tilt[r'] - E_base[r']
        gain[l] = vt @ r_measure - mu_measure
        # KL = (mu_r + Delta(r,r))/lam - log Zhat, with log Zhat computed in
        # log space (the shift used by _tilt_weights cancels out here).
        s = r_align / lam
        log_z = np.logaddexp.reduce(s) - np.log(n)
        kl[l] = (mu_align + (vt @ r_align - mu_align)) / lam - log_z
        ess[l] = 1.0 / np.square(vt).sum()
        top10[l] = np.sort(vt)[::-1][:10].sum()
    return kl, gain, ess, top10


# --------------------------------------------------------------------------
# 2. Best-of-N
# --------------------------------------------------------------------------

def bon_reward(r_align, r_measure, Ns):
    """E[r_measure of the r_align-argmax among N draws], for each N.

    Exact without-replacement order-statistic estimator: sort the pool by
    r_align ascending; the probability that rank i (1-based) is the maximum of
    a uniformly random N-subset is C(i-1, N-1) / C(n, N).  Unbiased for the
    N-sample BoN expectation whenever N <= n.  Computed in log space because
    C(n, N) overflows well before n = 4096.
    """
    r_align = np.asarray(r_align, dtype=np.float64)
    r_measure = np.atleast_2d(np.asarray(r_measure, dtype=np.float64))
    if r_measure.shape[0] != r_align.shape[0]:
        r_measure = r_measure.T
    n = r_align.shape[0]
    order = np.argsort(r_align, kind="stable")
    rm = r_measure[order]                              # ascending by r_align
    # log-factorial table: lf[k] = log(k!).  Integer arguments only, so this
    # replaces scipy.special.gammaln and keeps the module numpy-only.
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
    i = np.arange(1, n + 1)
    out = np.empty((len(Ns), rm.shape[1]))
    for t, N in enumerate(Ns):
        N = int(N)
        if N > n:
            out[t] = np.nan
            continue
        # log C(i-1, N-1) - log C(n, N), zero weight for i < N
        top = lf[i - 1] - lf[N - 1] - lf[np.maximum(i - N, 0)]
        logw = top - (lf[n] - lf[N] - lf[n - N])
        w = np.where(i >= N, np.exp(logw), 0.0)
        w = w / w.sum()
        out[t] = w @ rm
    return out


def bon_curve(r_align, r_measure, Ns):
    """(kl, gain) for best-of-N.  KL from Beirami et al. (2025):
    KL(BoN || pi_ref) = log N - (N-1)/N.  gain is relative to the pool mean."""
    Ns = np.asarray(Ns, dtype=np.int64)
    kl = np.log(Ns) - (Ns - 1) / Ns
    r_measure = np.atleast_2d(np.asarray(r_measure, dtype=np.float64))
    if r_measure.shape[0] != np.asarray(r_align).shape[0]:
        r_measure = r_measure.T
    gain = bon_reward(r_align, r_measure, Ns) - r_measure.mean(axis=0)
    return kl, gain


# --------------------------------------------------------------------------
# 3. MH-MOD chain at finite k
# --------------------------------------------------------------------------

def perm_average_alpha(lrho, n_steps, n_perms=4096, seed=0):
    """alpha[k, i] = P(independence-MH state after k steps is pool member i).

    Permutation-averaged (Rao-Blackwellised) over orderings of the pool: the
    proposals are iid, so any ordering is equally likely, and averaging over
    orderings removes the arbitrary stream order.  The init is the first
    element of each permutation, so alpha[0] is uniform — the k=0 state is a
    plain q draw, which is what makes `chain_kl` reduce to KL(q || pi_ref)
    there.

    Two details that matter because `chain_kl` feeds alpha through a
    sum(alpha log(R alpha)) term, which is convex and therefore turns Monte
    Carlo noise in alpha into upward BIAS rather than symmetric error:
      * alpha[0] is set to exactly 1/R (it is uniform by symmetry, so there
        is no reason to pay estimation noise for it) — otherwise the k=0
        point picks up a spurious ~+0.016 nats at R=17, n_perms=512;
      * the permutation average is vectorised over permutations, so n_perms
        can default high enough (4096) for the residual bias at k>0 to be
        well under the differences being plotted.

    lrho : (R,) recorded log-rho for the pool of one prompt.
    Returns (n_steps+1, R).
    """
    lrho = np.asarray(lrho, dtype=np.float64)
    R = lrho.shape[0]
    n_steps = min(n_steps, R - 1)
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_perms, R)), axis=1)   # iid orderings
    alpha = np.zeros((n_steps + 1, R))
    alpha[0] = 1.0 / R                                     # exact by symmetry
    cur = perms[:, 0]
    for k in range(1, n_steps + 1):
        cand = perms[:, k]
        # accept w.p. min(1, rho_cand / rho_cur)
        acc = np.log(rng.random(n_perms)) <= lrho[cand] - lrho[cur]
        cur = np.where(acc, cand, cur)
        alpha[k] = np.bincount(cur, minlength=R) / n_perms
    return alpha


def chain_kl(alpha, logq, logref, n_perms=None):
    """KL(pi_k || pi_ref) for each k, from the derivation in the module docstring.

        KL_k = sum_i alpha_i (log q_i - log pi_ref_i) + sum_i alpha_i log(R alpha_i)

    The first term is E_{pi_k}[log q - log pi_ref]; the second is the plug-in
    for KL(m_k || nu) at pool resolution R.

    alpha  : (K+1, R)   logq, logref : (R,)

    `n_perms` applies the Miller-Madow correction to the second term. That
    term is log R - H(alpha), and a plug-in H from a finite permutation sample
    is biased LOW by (S-1)/(2 n_perms) with S the number of occupied bins, so
    the KL is biased HIGH by the same amount. Un-corrected this is not a
    rounding detail: at R=512 with n_perms=4096 it is 511/8192 = 0.062 nats,
    which was enough to make the plotted MH trajectory drift AWAY from its own
    k->inf target. Note the bias grows with R, so enlarging the rollout pool
    makes it worse unless n_perms grows too -- pass n_perms and it cancels.
    k=0 is unaffected either way (alpha is set exactly uniform there).
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    logq = np.asarray(logq, dtype=np.float64)
    logref = np.asarray(logref, dtype=np.float64)
    R = logq.shape[0]
    base = alpha @ (logq - logref)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = np.where(alpha > 0, alpha * np.log(np.maximum(alpha, 1e-300) * R), 0.0)
    out = base + ent.sum(axis=1)
    if n_perms:
        S = (alpha > 0).sum(axis=1).astype(np.float64)
        corr = (S - 1) / (2.0 * n_perms)
        # k=0 is exempt: perm_average_alpha sets alpha[0] analytically to
        # exactly 1/R, so its entropy term is exactly 0 with no estimation
        # noise and nothing to correct. Applying the correction there would
        # push KL(q||pi_ref) -- an exact plain-MC quantity -- BELOW its true
        # value by (R-1)/(2 n_perms).
        corr[0] = 0.0
        out = out - corr
    return out


def chain_reward(alpha, r_measure):
    """E_{pi_k}[r_measure] for each k.  alpha (K+1, R), r_measure (R, J)."""
    r_measure = np.atleast_2d(np.asarray(r_measure, dtype=np.float64))
    if r_measure.shape[0] != np.asarray(alpha).shape[1]:
        r_measure = r_measure.T
    return np.asarray(alpha) @ r_measure


def chain_alpha_exact(lrho, n_steps):
    """alpha[k, i] = P(independence-MH state after k steps is pool member i),
    computed EXACTLY by iterating the transition kernel -- no Monte Carlo.

    Model: proposals are drawn iid from the pool (with replacement), which is
    the plug-in for the algorithm's "one fresh rollout per step" when the pool
    is the empirical stand-in for q. The kernel is then a plain R x R matrix

        P[i, j] = (1/R) min(1, rho_j / rho_i)          j != i
        P[i, i] = 1 - sum_{j != i} P[i, j]

    which satisfies detailed balance against pi propto rho (both sides equal
    min(rho_i, rho_j) / (R sum rho)), so alpha[k] -> the SNIS weights. alpha[0]
    is uniform, i.e. a plain q draw.

    Why this rather than `perm_average_alpha`. The two differ only in whether
    proposals are drawn with or without replacement from the same pool, an
    O(k/R) difference (3% at k=16, R=512). But this one carries no estimation
    noise at all, and that matters for the convergence deliverable: the metric
    there is |E_{alpha_k}[r] - E_{pi}[r]|, an absolute value that turns
    zero-mean noise in alpha into a positive FLOOR, so a permutation estimate
    would stop decaying at n_perms^{-1/2} rather than at the chain's own rate.
    Use `perm_average_alpha` where alpha feeds a convex functional (chain_kl),
    where its analytic alpha[0] and Miller-Madow handling are the point.

    lrho : (R,)   Returns (n_steps+1, R).
    """
    lrho = np.asarray(lrho, dtype=np.float64)
    R = lrho.shape[0]
    # min(1, rho_j/rho_i) = exp(min(0, lrho_j - lrho_i)), stable in lrho
    P = np.exp(np.minimum(0.0, lrho[None, :] - lrho[:, None])) / R
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, 1.0 - P.sum(axis=1))
    alpha = np.empty((n_steps + 1, R))
    alpha[0] = 1.0 / R
    for k in range(1, n_steps + 1):
        alpha[k] = alpha[k - 1] @ P
    return alpha


def snis_weights(lrho):
    """Self-normalised importance weights propto rho -- the chain's stationary
    law over the pool, and hence the p* the correction converges to."""
    lrho = np.asarray(lrho, dtype=np.float64)
    w = np.exp(lrho - lrho.max())
    return w / w.sum()


def chain_kl_pool_sensitivity(lrho, logq, logref, n_steps, sizes,
                              n_perms=256, seed=0):
    """Measure the finite-pool bias of `chain_kl` by re-running it on random
    sub-pools of the given sizes.  Returns {size: kl_array}.  A flat profile
    across sizes means the pool is large enough at that k."""
    rng = np.random.default_rng(seed)
    out = {}
    R = len(lrho)
    for s in sizes:
        if s > R:
            continue
        idx = rng.choice(R, size=s, replace=False)
        a = perm_average_alpha(np.asarray(lrho)[idx], min(n_steps, s - 1),
                               n_perms=n_perms, seed=seed)
        out[s] = chain_kl(a, np.asarray(logq)[idx], np.asarray(logref)[idx])
    return out


def greedy_kl(logref_greedy):
    """KL(delta_y || pi_ref) = -log pi_ref(y) for a deterministic decoder.

    Reported for the greedy-argmax MOD point.  This is the exact KL of the
    point mass the decoder actually induces; it is finite and is the standard
    way to place a deterministic decode on a KL axis.  It is NOT comparable to
    a sampler's KL as a "distance travelled" — a point mass pays the reference
    policy's full surprisal even when it sits at the mode — so EXP53 plots it
    as an annotated marker rather than as part of any frontier.
    """
    return -np.asarray(logref_greedy, dtype=np.float64)


# --------------------------------------------------------------------------
# self-test: exact enumeration in a small tabular setting
# --------------------------------------------------------------------------

def _selftest():
    rng = np.random.default_rng(0)
    n = 200_000

    # --- tilt estimators against an exact discrete target -------------------
    K = 6
    pref = rng.dirichlet(np.ones(K))
    r1 = rng.normal(size=K) * 2.0
    r2 = rng.normal(size=K) * 2.0
    w = 0.3
    ralign = w * r1 + (1 - w) * r2
    lam = 0.7
    exact_p = pref * np.exp(ralign / lam)
    exact_p /= exact_p.sum()
    exact_gain1 = exact_p @ r1 - pref @ r1
    exact_kl = float(exact_p @ np.log(exact_p / pref))

    draws = rng.choice(K, size=n, p=pref)
    kl, gain, ess, t10 = tilt_frontier(
        ralign[draws], np.stack([r1[draws], r2[draws]], 1), [lam])
    assert abs(gain[0, 0] - exact_gain1) < 0.02, (gain[0, 0], exact_gain1)
    assert abs(kl[0] - exact_kl) < 0.02, (kl[0], exact_kl)
    assert 0 < ess[0] <= n and 0 < t10[0] <= 1

    # --- BoN order statistics against brute force --------------------------
    pool_a = rng.normal(size=40)
    pool_m = rng.normal(size=(40, 1))
    N = 4
    got = bon_reward(pool_a, pool_m, [N])[0, 0]
    # brute force over all C(40,4) subsets is 91390 — cheap enough
    from itertools import combinations
    tot, cnt = 0.0, 0
    for c in combinations(range(40), N):
        tot += pool_m[c[int(np.argmax(pool_a[list(c)]))], 0]
        cnt += 1
    assert abs(got - tot / cnt) < 1e-9, (got, tot / cnt)

    # --- chain_kl endpoints -------------------------------------------------
    R = 12
    lrho = rng.normal(size=R) * 1.5
    logq = rng.normal(size=R) * 3 - 40
    logref = rng.normal(size=R) * 3 - 42
    a = perm_average_alpha(lrho, n_steps=R - 1, n_perms=200_000, seed=1)
    kls = chain_kl(a, logq, logref)

    # k=0 must be the plain q KL
    assert abs(kls[0] - (logq - logref).mean()) < 0.02, kls[0]

    # k -> inf must be the SNIS KL used elsewhere in this project
    wbar = np.exp(lrho - lrho.max())
    wbar /= wbar.sum()
    snis = float(wbar @ (logq + lrho - logref)
                 - (np.logaddexp.reduce(lrho) - np.log(R)))
    a_inf = chain_kl(wbar[None, :], logq, logref)[0]
    assert abs(a_inf - snis) < 1e-9, (a_inf, snis)
    # and the chain should be close to it by the end of the pool
    assert abs(kls[-1] - snis) < 0.25, (kls[-1], snis)

    # --- exact chain marginals -------------------------------------------
    ae = chain_alpha_exact(lrho, n_steps=300)
    assert np.allclose(ae.sum(axis=1), 1.0)
    assert np.allclose(ae[0], 1.0 / R)
    # stationarity: the SNIS weights are a fixed point of the kernel
    Pk = np.exp(np.minimum(0.0, lrho[None, :] - lrho[:, None])) / R
    np.fill_diagonal(Pk, 0.0)
    np.fill_diagonal(Pk, 1.0 - Pk.sum(axis=1))
    assert np.allclose(snis_weights(lrho) @ Pk, snis_weights(lrho), atol=1e-14)
    # and the chain reaches it
    assert np.abs(ae[-1] - snis_weights(lrho)).max() < 1e-6, \
        np.abs(ae[-1] - snis_weights(lrho)).max()
    # exact vs permutation-averaged: same law up to the with/without-
    # replacement difference, which is O(k/R)
    r_probe = rng.normal(size=R)
    d_ex = float(ae[3] @ r_probe)
    d_pm = float(perm_average_alpha(lrho, 3, n_perms=400_000, seed=2)[3]
                 @ r_probe)
    assert abs(d_ex - d_pm) < 0.05, (d_ex, d_pm)

    print("harness.limits selftest OK")
    print(f"  tilt   gain {gain[0,0]:+.4f} vs exact {exact_gain1:+.4f} | "
          f"KL {kl[0]:.4f} vs exact {exact_kl:.4f}")
    print(f"  BoN    {got:.6f} vs brute force {tot/cnt:.6f}")
    print(f"  chain  k=0 {kls[0]:.4f} vs E_q[logq-logref] "
          f"{(logq-logref).mean():.4f} | k={len(kls)-1} {kls[-1]:.4f} vs "
          f"SNIS {snis:.4f}")
    print(f"  exact  alpha_3.r {d_ex:+.4f} vs perm-averaged {d_pm:+.4f} | "
          f"|alpha_40 - SNIS|_max {np.abs(ae[-1]-snis_weights(lrho)).max():.2e}")


if __name__ == "__main__":
    _selftest()
