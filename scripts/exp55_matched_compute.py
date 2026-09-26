"""Matched-compute comparison in the enumerable setting (EXP55b/EXP57).

The closest prior work samples powered, tilted and product targets by
sequential Monte Carlo and by replica exchange (He et al., 2026). The paper's
offline baselines -- SIR, argmax-rho, rejection -- can all be reconstructed
from a recorded pool of complete rollouts. SMC and replica exchange cannot:
SMC resamples across particles at intermediate prefixes, and replica exchange
holds states at several targets, so neither is a function of a pool of
finished sequences. They need a sampler, and this is the one setting in this
paper where that sampler can be written down and the answer checked exactly.

TWO replica-exchange baselines, which are different algorithms:

  same-space tempered RE   replicas at q rho^beta on COMPLETE sequences,
                           local independence-MH update per replica plus
                           adjacent temperature swaps.  This is ordinary
                           parallel tempering, NOT He et al.'s method.

  length-space RE          replicas at DIFFERENT SEQUENCE LENGTHS n_m = mB,
                           replica m targeting gamma_{n_m} propto prod_{t<=n_m}
                           g_w(y_t|y_<t).  The cross-space move truncates the
                           longer state and extends the shorter one by a fresh
                           chunk c ~ q_w(.|x), accepting on
                               G_n(x,c)/G_n(y^-,d),
                               G_n(a,c) = prod_{tau=n+1}^{n+B} z_w(h_tau).
                           This is the He-style accelerated ladder.  Its
                           detailed balance is verified exactly by
                           `--verify` (every edge, four instances, plus the
                           joint odd/even sweep kernel and the top replica's
                           marginal).

BUDGET.  Every method is charged in TOKEN EVALUATIONS -- one per per-prefix
conditional evaluation -- and converted to "decodes" of T tokens.  Nothing is
free: the length-ladder's prefix replicas are charged for their initialisation
at 0 + B + 2B + ... + T tokens, and every chunk drawn during a sweep is
charged.  At T=6, B=2 the ladder costs 12 tokens to initialise and 6 per
odd/even sweep pair, so seven pairs give 54 = 9T exactly; at T=10, B=2 it is
30 + 6x10 = 90 = 9T.  The code asserts the total.

METRIC.  Total variation to p*, and -- because a TV over a large state space
is not estimable from any feasible number of runs -- a coarse-grained TV over
32 bins of l_rho, which is a LOWER BOUND on TV and whose Monte Carlo bias is
small enough to resolve.  Both are reported as the mean over J independent
replicate batches with the across-replicate standard deviation, so every entry
carries Monte Carlo uncertainty.  An empirical distribution sits at a positive
distance from its own population law, so both columns are biased UPWARD; the
size of that bias is reported as a separate row (an exact p*-sample of the same
size), and it is a bias present in every row, not a threshold below which
differences are meaningless.

    python scripts/exp55_matched_compute.py --verify
    python scripts/exp55_matched_compute.py --config base peaky long \
        --runs 750000 --reps 8
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import experiment as E                                          # noqa: E402


# --------------------------------------------------------------------------
# builder that also returns the per-prefix tables SMC needs
# --------------------------------------------------------------------------
def build_full(cfg, seed=0):
    """experiment.build, plus the per-node conditionals it discards.

    Reproduces the same rng stream, and asserts the enumerated q, lrho and
    logpstar agree with experiment.build to 1e-12, so this is the same problem
    and not a look-alike.
    """
    V, T, M, alpha = cfg["V"], cfg["T"], cfg["M"], cfg["alpha"]
    rng = np.random.default_rng(seed)
    offsets = [(V ** l - 1) // (V - 1) for l in range(T + 1)]
    P = offsets[T]
    probs = rng.dirichlet(np.full(V, alpha), size=(M, P))
    logpi = np.log(np.clip(probs, 1e-300, None))
    w = rng.dirichlet(np.ones(M))
    logg = np.tensordot(w, logpi, axes=(0, 0))
    logzloc = np.logaddexp.reduce(logg, axis=1)          # (P,)  log z(h)
    logqloc = logg - logzloc[:, None]                    # (P,V) log q(.|h)

    ref = E.build(cfg, np.random.default_rng(seed))
    assert np.allclose(ref["logq"], _enumerate(logqloc, offsets, V, T), atol=1e-12)
    return dict(offsets=offsets, logqloc=logqloc, logzloc=logzloc,
                V=V, T=T, S=V ** T, q=ref["q"], lrho=ref["lrho"],
                logpstar=ref["logpstar"], pstar=np.exp(ref["logpstar"]))


def _enumerate(logqloc, offsets, V, T):
    S = V ** T
    idx = np.arange(S, dtype=np.int64)
    out = np.zeros(S)
    for t in range(1, T + 1):
        node = offsets[t - 1] + idx // V ** (T - t + 1)
        dig = (idx // V ** (T - t)) % V
        out += logqloc[node, dig]
    return out


# --------------------------------------------------------------------------
# one shared primitive: draw `n` sequences from q, returning (index, log rho)
# --------------------------------------------------------------------------
def draw_q(pb, n, rng):
    """n i.i.d. q-rollouts, generated prefix by prefix exactly as a decoder
    would, accumulating log rho = sum_t log z(h_t) on the way."""
    V, T, off = pb["V"], pb["T"], pb["offsets"]
    qloc, zloc = pb["logqloc"], pb["logzloc"]
    prefix = np.zeros(n, dtype=np.int64)
    lr = np.zeros(n)
    for t in range(T):
        node = off[t] + prefix
        lr += zloc[node]
        p = np.exp(qloc[node])                              # (n, V)
        u = rng.random((n, 1))
        dig = (np.cumsum(p, axis=1) < u).sum(axis=1)
        prefix = prefix * V + dig
    return prefix, lr


def draw_smc(pb, n_runs, n_particles, rng, resample_every=1, adaptive=False):
    """Bootstrap SMC for ptilde = prod_t g(y_t|h_t) with proposal q.

    The incremental weight is exactly z(h_t), by the same telescoping that
    gives the paper's correction identity, so no twist function is needed and
    this is the natural SMC baseline for this target. One particle is returned
    per run, drawn from the final normalised weights.
    """
    V, T, off = pb["V"], pb["T"], pb["offsets"]
    qloc, zloc = pb["logqloc"], pb["logzloc"]
    N, Pn = n_runs, n_particles
    prefix = np.zeros((N, Pn), dtype=np.int64)
    lw = np.zeros((N, Pn))
    for t in range(T):
        node = off[t] + prefix
        lw += zloc[node]                                    # incremental weight
        p = np.exp(qloc[node])                              # (N, Pn, V)
        u = rng.random((N, Pn, 1))
        dig = (np.cumsum(p, axis=2) < u).sum(axis=2)
        prefix = prefix * V + dig
        if t < T - 1 and (adaptive or (t + 1) % resample_every == 0):
            w = _norm(lw)
            if adaptive:
                # standard practice: resample only when ESS drops below Pn/2,
                # which is strictly fairer to SMC than resampling every step
                # (every-step resampling adds avoidable path degeneracy).
                ess = 1.0 / np.sum(w * w, axis=1)           # (N,)
                hit = ess < 0.5 * Pn
                if not hit.any():
                    continue
                idx = _cat(w, rng)
                idx = np.where(hit[:, None], idx,
                               np.arange(Pn)[None, :])
                prefix = np.take_along_axis(prefix, idx, axis=1)
                lw = np.where(hit[:, None], 0.0, lw)
            else:
                idx = _cat(w, rng)                          # (N, Pn)
                prefix = np.take_along_axis(prefix, idx, axis=1)
                lw = np.zeros((N, Pn))                      # reset after resample
    w = _norm(lw)
    pick = _cat(w, rng)[:, :1]
    return np.take_along_axis(prefix, pick, axis=1)[:, 0]


def _norm(lw):
    m = lw.max(axis=1, keepdims=True)
    w = np.exp(lw - m)
    return w / w.sum(axis=1, keepdims=True)


def _cat(w, rng):
    """Multinomial resampling: (N, Pn) categorical draws per row."""
    c = np.cumsum(w, axis=1)
    u = rng.random((w.shape[0], w.shape[1]))
    return (c[:, None, :] < u[:, :, None]).sum(axis=2).clip(0, w.shape[1] - 1)


def draw_mh(pb, n_runs, k, rng):
    """Independence MH, k steps, q-initialised. 1 + k decodes."""
    cur, lrc = draw_q(pb, n_runs, rng)
    for _ in range(k):
        prop, lrp = draw_q(pb, n_runs, rng)
        acc = np.log(rng.random(n_runs)) <= lrp - lrc
        cur = np.where(acc, prop, cur)
        lrc = np.where(acc, lrp, lrc)
    return cur


def draw_sir(pb, n_runs, n_cand, rng):
    """SIR over n_cand i.i.d. q-draws, weights proportional to rho."""
    idx = np.empty((n_runs, n_cand), dtype=np.int64)
    lr = np.empty((n_runs, n_cand))
    for j in range(n_cand):
        idx[:, j], lr[:, j] = draw_q(pb, n_runs, rng)
    pick = _cat(_norm(lr), rng)[:, :1]
    return np.take_along_axis(idx, pick, axis=1)[:, 0]


def draw_bon(pb, n_runs, n_cand, rng):
    """max-lrho-of-n_cand: the argmax heuristic, not a sampler."""
    idx = np.empty((n_runs, n_cand), dtype=np.int64)
    lr = np.empty((n_runs, n_cand))
    for j in range(n_cand):
        idx[:, j], lr[:, j] = draw_q(pb, n_runs, rng)
    return np.take_along_axis(idx, lr.argmax(axis=1)[:, None], axis=1)[:, 0]


def draw_re(pb, n_runs, betas, sweeps, rng):
    """SAME-SPACE TEMPERED replica exchange (parallel tempering) over the
    ladder p_beta propto q rho^beta on COMPLETE sequences.  This is not
    He et al.'s length-space method; `draw_lre` is.

    Fully specified:
      target of replica i      p_i propto q(y) rho(y)^{beta_i}
      initialisation           each replica an independent q-draw (1 decode)
      local update             independence proposal y' ~ q, accepted with
                               min(1, (rho(y')/rho(y))^{beta_i})  (1 decode)
      order within a sweep     all replicas updated locally, then adjacent
                               swaps attempted in increasing i
      swap acceptance          min(1, (rho_j/rho_i)^{beta_i - beta_j})
      returned sample          the beta = 1 replica
      cost                     len(betas) * (1 + sweeps) decodes; swaps need
                               no additional model forward passes, though they
                               incur bookkeeping
    """
    L = len(betas)
    b = np.asarray(betas, float)
    cur = np.empty((n_runs, L), dtype=np.int64)
    lrc = np.empty((n_runs, L))
    for i in range(L):
        cur[:, i], lrc[:, i] = draw_q(pb, n_runs, rng)
    for _ in range(sweeps):
        for i in range(L):
            prop, lrp = draw_q(pb, n_runs, rng)
            acc = np.log(rng.random(n_runs)) <= b[i] * (lrp - lrc[:, i])
            cur[:, i] = np.where(acc, prop, cur[:, i])
            lrc[:, i] = np.where(acc, lrp, lrc[:, i])
        for i in range(L - 1):                              # adjacent swaps
            d = (b[i] - b[i + 1]) * (lrc[:, i + 1] - lrc[:, i])
            sw = np.log(rng.random(n_runs)) <= d
            for arr in (cur, lrc):
                a_, c_ = arr[:, i].copy(), arr[:, i + 1].copy()
                arr[:, i] = np.where(sw, c_, a_)
                arr[:, i + 1] = np.where(sw, a_, c_)
    return cur[:, 0]


# --------------------------------------------------------------------------
# He-style LENGTH-SPACE replica exchange
# --------------------------------------------------------------------------
def lre_pairs_for_budget(T, B, budget):
    """Number of complete odd/even sweep pairs affordable at `budget` decodes.

    Charges initialisation (0 + B + ... + T tokens) and B tokens for every
    edge move.  Raises if the budget is not met exactly.
    """
    lens = list(range(0, T + 1, B))
    init = sum(lens)
    per_pair = (len(lens) - 1) * B
    rem = budget * T - init
    pairs, r = divmod(rem, per_pair)
    if r != 0 or pairs < 1:
        raise ValueError(f"T={T} B={B} budget={budget}: init={init}, "
                         f"per pair={per_pair}, remainder {r}")
    return pairs, init, per_pair


def draw_lre(pb, n_runs, B, pairs, rng):
    """He-style LENGTH-SPACE replica exchange.

    Replica m holds a prefix of length n_m = mB and targets
    gamma_{n_m}(y_{1:n_m}) propto prod_{t<=n_m} g_w(y_t | y_{<t}); the top
    replica (m = T/B) therefore targets ptilde = p* itself.

      initialisation   replica m is an independent q_w draw of length n_m
                       (n_m token evaluations)
      cross-space move on edge (m, m+1): let x be the length-n state and
                       y = (y^-, d) the length-(n+B) one.  Draw a fresh chunk
                       c ~ q_w(. | x) (B token evaluations) and propose the
                       pair (y^-, x||c), accepting with
                           min{1, G_n(x,c) / G_n(y^-,d)},
                           G_n(a,c) = prod_{tau=n+1}^{n+B} z_w(h_tau).
                       No forward pass is needed for G_n(y^-,d): those
                       per-step normalisers were computed when y was built and
                       are carried with the state.
      sweep order      even edges (0,1),(2,3),... then odd edges (1,2),(3,4),
                       ...; the edges within a parity are non-overlapping.
      returned sample  the top, full-length replica.

    Detailed balance of every edge kernel, and invariance of the product
    target under a full odd/even sweep, are verified exactly by `verify_lre`.
    """
    V, T, off = pb["V"], pb["T"], pb["offsets"]
    qloc, zloc = pb["logqloc"], pb["logzloc"]
    lens = list(range(0, T + 1, B))
    E_ = len(lens) - 1
    Nc = V ** B
    st = [np.zeros(n_runs, dtype=np.int64) for _ in lens]
    zs = [np.zeros((n_runs, n)) for n in lens]
    for m, n in enumerate(lens):                        # independent init
        p = np.zeros(n_runs, dtype=np.int64)
        for t in range(n):
            node = off[t] + p
            zs[m][:, t] = zloc[node]
            pr = np.exp(qloc[node])
            u = rng.random((n_runs, 1))
            p = p * V + (np.cumsum(pr, axis=1) < u).sum(axis=1)
        st[m] = p
    for _ in range(pairs):
        for par in (0, 1):
            for e in range(par, E_, 2):
                n = lens[e]
                ymin = st[e + 1] // Nc
                lgy = zs[e + 1][:, n:].sum(axis=1)      # log G_n(y^-, d)
                p = st[e].copy()
                newz = np.empty((n_runs, B))
                for j in range(B):                      # c ~ q_w(.|x)
                    node = off[n + j] + p
                    newz[:, j] = zloc[node]
                    pr = np.exp(qloc[node])
                    u = rng.random((n_runs, 1))
                    p = p * V + (np.cumsum(pr, axis=1) < u).sum(axis=1)
                lgx = newz.sum(axis=1)                  # log G_n(x, c)
                acc = np.log(rng.random(n_runs)) <= lgx - lgy
                oldx, oldzx = st[e].copy(), zs[e].copy()
                st[e] = np.where(acc, ymin, oldx)
                zs[e] = np.where(acc[:, None], zs[e + 1][:, :n], oldzx)
                st[e + 1] = np.where(acc, p, st[e + 1])
                zs[e + 1] = np.where(
                    acc[:, None], np.concatenate([oldzx, newz], axis=1),
                    zs[e + 1])
    return st[-1]


# --------------------------------------------------------------------------
# exact verification of the length-space move
# --------------------------------------------------------------------------
def _level_tables(pb, n):
    """logq_n(x) and l_rho_n(x) for every length-n prefix (base-V code)."""
    V, off, qloc, zloc = pb["V"], pb["offsets"], pb["logqloc"], pb["logzloc"]
    lq = np.zeros(V ** n)
    lr = np.zeros(V ** n)
    idx = np.arange(V ** n, dtype=np.int64)
    for t in range(n):
        pfx = idx // V ** (n - t)
        d = (idx // V ** (n - t - 1)) % V
        node = off[t] + pfx
        lq += qloc[node, d]
        lr += zloc[node]
    return lq, lr


def _ext_tables(pb, n, B):
    """log G_n(a,c), log q_w(c|a) and the resulting length-(n+B) code."""
    V, off, qloc, zloc = pb["V"], pb["offsets"], pb["logqloc"], pb["logzloc"]
    Nx, Nc = V ** n, V ** B
    A = np.repeat(np.arange(Nx), Nc)
    C = np.tile(np.arange(Nc), Nx)
    p = A.copy()
    lg = np.zeros(Nx * Nc)
    lq = np.zeros(Nx * Nc)
    for j in range(B):
        node = off[n + j] + p
        d = (C // V ** (B - 1 - j)) % V
        lg += zloc[node]
        lq += qloc[node, d]
        p = p * V + d
    return lg.reshape(Nx, Nc), lq.reshape(Nx, Nc), p.reshape(Nx, Nc)


def _pair_kernel(pb, n, B):
    """Exact transition matrix of the length-space move on the pair
    (length n, length n+B), together with its product target."""
    V = pb["V"]
    Nx, Ny, Nc = V ** n, V ** (n + B), V ** B
    lgG, lqc, dest = _ext_tables(pb, n, B)
    lq_x, lr_x = _level_tables(pb, n)
    lq_y, lr_y = _level_tables(pb, n + B)
    gx = np.exp(lq_x + lr_x)
    gx /= gx.sum()
    gy = np.exp(lq_y + lr_y)
    gy /= gy.sum()
    pi = np.outer(gx, gy).ravel()
    K = np.zeros((Nx * Ny, Nx * Ny))
    for x in range(Nx):
        for y in range(Ny):
            s = x * Ny + y
            ymin, d = y // Nc, y % Nc
            base = lgG[ymin, d]
            for c in range(Nc):
                pr = math.exp(lqc[x, c])
                a = min(1.0, math.exp(lgG[x, c] - base))
                K[s, ymin * Ny + dest[x, c]] += pr * a
                K[s, s] += pr * (1.0 - a)
    return K, pi


def verify_lre(instances=((3, 4, 2, 3), (2, 6, 2, 3), (2, 6, 3, 2),
                          (4, 4, 2, 3)),
               joint=((3, 4, 2, 3), (2, 6, 2, 3)), mc=(4, 4, 2, 3),
               mc_runs=400_000, mc_pairs=40, seed=0):
    """Exact detailed balance of every edge kernel, invariance of the product
    target under a full odd/even sweep, the top replica's marginal, and a
    Monte Carlo check that the vectorised sampler realises that kernel."""
    print("\nLength-space replica exchange: exact verification")
    ok = True
    for (V, T, B, M) in instances:
        pb = build_full(dict(name="chk", M=M, V=V, T=T, alpha=0.5),
                        seed=V * 10 + T)
        print(f"  V={V} T={T} B={B} m={M}")
        for n in range(0, T, B):
            K, pi = _pair_kernel(pb, n, B)
            rs = float(np.abs(K.sum(axis=1) - 1).max())
            F = pi[:, None] * K
            db = float(np.abs(F - F.T).max())
            stat = float(np.abs(pi @ K - pi).max())
            print(f"    edge {n:2d} <-> {n + B:2d}  states {K.shape[0]:5d}   "
                  f"row sums {rs:.1e}   detailed balance {db:.1e}   "
                  f"|piK-pi| {stat:.1e}")
            ok &= rs < 1e-12 and db < 1e-13 and stat < 1e-13
    for (V, T, B, M) in joint:
        pb = build_full(dict(name="chk", M=M, V=V, T=T, alpha=0.5),
                        seed=V * 10 + T)
        e, tv = _joint_sweep_check(pb, B)
        print(f"  joint ladder V={V} T={T} B={B}: |pi K_sweep - pi| = "
              f"{e:.1e}, TV(top marginal, p*) = {tv:.1e}")
        ok &= e < 1e-13 and tv < 1e-13
    V, T, B, M = mc
    pb = build_full(dict(name="chk", M=M, V=V, T=T, alpha=0.5), seed=V * 10 + T)
    rng = np.random.default_rng(11)
    idx = draw_lre(pb, mc_runs, B, mc_pairs, rng)
    cnt = np.bincount(idx, minlength=pb["S"]) / mc_runs
    tv = 0.5 * float(np.abs(cnt - pb["pstar"]).sum())
    fl = _floor_tv(pb, mc_runs, np.random.default_rng(12))
    print(f"  sampler at V={V} T={T} B={B}, {mc_pairs} sweep pairs, "
          f"{mc_runs:,} runs: TV to p* = {tv:.4f} against an exact "
          f"p*-sample's {fl:.4f}")
    ok &= tv < 3 * fl
    print(f"  all checks pass: {ok}")
    return ok


def _joint_sweep_check(pb, B):
    """Stationarity of the full odd/even sweep kernel over the whole ladder,
    and the top replica's marginal under it."""
    V, T = pb["V"], pb["T"]
    lens = list(range(0, T + 1, B))
    sizes = [V ** n for n in lens]
    tot = int(np.prod(sizes))
    strides, acc = [], 1
    for s in reversed(sizes):
        strides.append(acc)
        acc *= s
    strides = list(reversed(strides))

    def unpack(i):
        return [(i // strides[m]) % sizes[m] for m in range(len(sizes))]

    pis = []
    for n in lens:
        lq, lr = _level_tables(pb, n)
        g = np.exp(lq + lr)
        pis.append(g / g.sum())
    pi = np.empty(tot)
    for i in range(tot):
        st = unpack(i)
        pi[i] = float(np.prod([pis[m][st[m]] for m in range(len(sizes))]))
    Ny = {e: V ** lens[e + 1] for e in range(len(lens) - 1)}
    Kfull = np.eye(tot)
    order = ([e for e in range(len(lens) - 1) if e % 2 == 0]
             + [e for e in range(len(lens) - 1) if e % 2 == 1])
    for e in order:
        Ke, _ = _pair_kernel(pb, lens[e], B)
        Kl = np.zeros((tot, tot))
        for i in range(tot):
            st = unpack(i)
            row = Ke[st[e] * Ny[e] + st[e + 1]]
            for s2 in np.nonzero(row)[0]:
                x2, y2 = s2 // Ny[e], s2 % Ny[e]
                j = (i + (x2 - st[e]) * strides[e]
                     + (y2 - st[e + 1]) * strides[e + 1])
                Kl[i, j] += row[s2]
        Kfull = Kfull @ Kl
    marg = np.zeros(sizes[-1])
    for i in range(tot):
        marg[unpack(i)[-1]] += pi[i]
    return (float(np.abs(pi @ Kfull - pi).max()),
            0.5 * float(np.abs(marg - pb["pstar"]).sum()))


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def tv_from_counts(counts, pstar):
    mu = counts / counts.sum()
    return 0.5 * float(np.abs(mu - pstar).sum())


def bin_map(pb, n_bins=32):
    """A partition of the state space into n_bins l_rho quantile cells under
    p*.  TV on the induced coarse-graining is a LOWER BOUND on TV, and is
    estimable at sample sizes where the full TV is not."""
    lr = pb["lrho"]
    order = np.argsort(lr)
    c = np.cumsum(pb["pstar"][order])
    edges = np.searchsorted(c, np.linspace(0, 1, n_bins + 1)[1:-1])
    lab = np.zeros(pb["S"], dtype=np.int64)
    lab[order] = np.searchsorted(edges, np.arange(pb["S"]), side="right")
    target = np.bincount(lab, weights=pb["pstar"], minlength=n_bins)
    return lab, target


def _floor_tv(pb, n, rng):
    cum = np.cumsum(pb["pstar"])
    idx = np.searchsorted(cum, rng.random(n)).clip(0, pb["S"] - 1)
    return tv_from_counts(np.bincount(idx, minlength=pb["S"]), pb["pstar"])


def run_method(fn, pb, n_runs, chunk, rng, lab=None, n_bins=32):
    """Returns (TV to p*, coarse TV) for one replicate batch of n_runs."""
    counts = np.zeros(pb["S"])
    done = 0
    while done < n_runs:
        m = min(chunk, n_runs - done)
        idx = fn(m, rng)
        counts += np.bincount(idx, minlength=pb["S"])
        done += m
    tv = tv_from_counts(counts, pb["pstar"])
    ctv = None
    if lab is not None:
        lab_, target = lab
        b = np.bincount(lab_, weights=counts, minlength=n_bins)
        b = b / b.sum()
        ctv = 0.5 * float(np.abs(b - target).sum())
    return tv, ctv


def exact_mh_tv(pb, k):
    """MH's k-step law exactly, by iterating the sorted kernel."""
    prob = dict(lrho=pb["lrho"], q=pb["q"], S=pb["S"],
                logpstar=pb["logpstar"])
    order, lr, qs, rej = E.sorted_kernel_parts(prob)
    ps = pb["pstar"][order]
    mu = qs.copy()
    for _ in range(k):
        mu = E.mh_step_sorted(mu, qs, lr, rej)
    return 0.5 * float(np.abs(mu - ps).sum())


def exact_mh_ctv(pb, k, lab):
    """The same k-step law, coarse-grained onto the l_rho bins."""
    prob = dict(lrho=pb["lrho"], q=pb["q"], S=pb["S"],
                logpstar=pb["logpstar"])
    order, lr, qs, rej = E.sorted_kernel_parts(prob)
    mu = qs.copy()
    for _ in range(k):
        mu = E.mh_step_sorted(mu, qs, lr, rej)
    full = np.zeros(pb["S"])
    full[order] = mu
    lab_, target = lab
    b = np.bincount(lab_, weights=full, minlength=len(target))
    return 0.5 * float(np.abs(b / b.sum() - target).sum())


# --------------------------------------------------------------------------
def realisations(cfg_name, n_real=5, runs=400_000, reps=4, chunk=100_000,
                 budget=9, bins=32, B=2):
    """The same equal-budget comparison across INDEPENDENT draws of the random
    policies, so that the table is not one realisation's answer.

    Each realisation redraws the m policies and the weight vector from the same
    generator at a new seed, exactly as `experiment.py` does per replication.
    """
    cfg = [c for c in E.CONFIGS if c["name"] == cfg_name][0]
    T = cfg["T"]
    pairs, init_tok, per_pair = lre_pairs_for_budget(T, B, budget)
    print(f"\n--- across-realisation spread, config {cfg_name}: {n_real} "
          f"independent draws of the\n    policies and weights, "
          f"{reps} x {runs:,} runs each. Coarse TV ({bins} bins).")
    names, acc = None, {}
    for r in range(n_real):
        pb = build_full(cfg, seed=r)
        lab = bin_map(pb, bins)
        rng = np.random.default_rng(5000 + r)
        ms = [("q, uncorrected", lambda m, rr: draw_q(pb, m, rr)[0]),
              (f"MH, k={budget-1}",
               lambda m, rr: draw_mh(pb, m, budget - 1, rr)),
              (f"SIR, N={budget}", lambda m, rr: draw_sir(pb, m, budget, rr)),
              (f"max-lrho-of-{budget}",
               lambda m, rr: draw_bon(pb, m, budget, rr)),
              (f"SMC, P={budget}, adaptive",
               lambda m, rr: draw_smc(pb, m, budget, rr, adaptive=True)),
              ("same-space RE, 3 betas x 2 sweeps",
               lambda m, rr: draw_re(pb, m, [1.0, 0.5, 0.0], 2, rr)),
              (f"length-space RE, B={B}",
               lambda m, rr: draw_lre(pb, m, B, pairs, rr))]
        names = [n for n, _ in ms] + ["floor"]
        for n, fn in ms:
            v = [run_method(fn, pb, runs, chunk, rng, lab, bins)[1]
                 for _ in range(reps)]
            acc.setdefault(n, []).append(float(np.mean(v)))
        fl = [run_method(
            lambda m, rr: np.searchsorted(
                np.cumsum(pb["pstar"]), rr.random(m)).clip(0, pb["S"] - 1),
            pb, runs, chunk, np.random.default_rng(700 + r), lab, bins)[1]
            for _ in range(reps)]
        acc.setdefault("floor", []).append(float(np.mean(fl)))
    print(f"    {'method':<36} {'mean':>9} {'sd':>9} {'min':>9} {'max':>9}"
          f"   per-realisation")
    for n in names:
        v = np.asarray(acc[n])
        print(f"    {n:<36} {v.mean():9.4f} {v.std(ddof=1):9.4f} "
              f"{v.min():9.4f} {v.max():9.4f}   "
              + " ".join(f"{x:.4f}" for x in v))
    best = {}
    for r in range(n_real):
        cand = [n for n in names if n != "floor"]
        best[r] = min(cand, key=lambda n: acc[n][r])
    print(f"    best method per realisation: "
          + ", ".join(f"{r}:{best[r]}" for r in range(n_real)))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["base", "peaky", "long"])
    ap.add_argument("--runs", type=int, default=750_000,
                    help="runs per replicate batch")
    ap.add_argument("--reps", type=int, default=8,
                    help="independent replicate batches, for the MC error")
    ap.add_argument("--chunk", type=int, default=150_000)
    ap.add_argument("--budget", type=int, default=9)
    ap.add_argument("--bins", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--realisations", type=int, default=0,
                    help="run the across-realisation spread with this many "
                         "independent policy draws instead of the main table")
    a = ap.parse_args()

    if a.verify:
        verify_lre()
        return
    if a.realisations:
        for name in a.config:
            realisations(name, n_real=a.realisations, runs=a.runs,
                         reps=a.reps, chunk=a.chunk, budget=a.budget,
                         bins=a.bins)
        return

    print(f"\nMatched-compute comparison in the enumerable setting, budget = "
          f"{a.budget} decodes\nper returned sample. {a.reps} independent "
          f"replicate batches of {a.runs:,} runs each\n(total "
          f"{a.reps * a.runs:,} per method); entries are mean +- sd across "
          f"replicates.\n")
    for name in a.config:
        cfg = [c for c in E.CONFIGS if c["name"] == name][0]
        pb = build_full(cfg, seed=a.seed)
        T, B = cfg["T"], 2
        Bd = a.budget
        pairs, init_tok, per_pair = lre_pairs_for_budget(T, B, Bd)
        lens = list(range(0, T + 1, B))
        lab = bin_map(pb, a.bins)
        methods = [
            ("q, uncorrected", lambda m, r: draw_q(pb, m, r)[0], 1),
            (f"MH, k={Bd - 1}", lambda m, r: draw_mh(pb, m, Bd - 1, r), Bd),
            (f"SIR, N={Bd}", lambda m, r: draw_sir(pb, m, Bd, r), Bd),
            (f"max-lrho-of-{Bd}", lambda m, r: draw_bon(pb, m, Bd, r), Bd),
            (f"SMC, P={Bd}, resample/step",
             lambda m, r: draw_smc(pb, m, Bd, r), Bd),
            (f"SMC, P={Bd}, adaptive ESS<P/2",
             lambda m, r: draw_smc(pb, m, Bd, r, adaptive=True), Bd),
            ("same-space RE, 3 betas x 2 sweeps",
             lambda m, r: draw_re(pb, m, [1.0, 0.5, 0.0], 2, r), 9),
            (f"length-space RE, B={B}, {pairs} pairs",
             lambda m, r: draw_lre(pb, m, B, pairs, r), Bd),
        ]
        extra = [("same-space RE, 2 betas x 3 sweeps  [8 decodes]",
                  lambda m, r: draw_re(pb, m, [1.0, 0.5], 3, r), 8)]

        print(f"--- config {name}  (V={cfg['V']}, T={T}, alpha={cfg['alpha']},"
              f" S={pb['S']:,})")
        print(f"    length ladder: replicas at lengths {lens}, chunk B={B}, "
              f"init {init_tok} tokens,\n    {per_pair} tokens per odd/even "
              f"sweep pair, {pairs} pairs -> "
              f"{init_tok + pairs * per_pair} = {Bd}T tokens.")
        assert init_tok + pairs * per_pair == Bd * T
        hdr = (f"    {'method':<36} {'dec':>4} {'TV to p*':>18} "
               f"{'coarse TV (32 bins)':>22}")
        print(hdr)
        rng = np.random.default_rng(1234)
        for lab_txt, fn, cost in methods + extra:
            tvs, ctvs = [], []
            for r in range(a.reps):
                tv, ctv = run_method(fn, pb, a.runs, a.chunk, rng, lab,
                                     a.bins)
                tvs.append(tv)
                ctvs.append(ctv)
            tvs, ctvs = np.asarray(tvs), np.asarray(ctvs)
            ex = ""
            if lab_txt.startswith("MH,"):
                ex = (f"  exact {exact_mh_tv(pb, Bd - 1):.4f} / "
                      f"{exact_mh_ctv(pb, Bd - 1, lab):.4f}")
            elif lab_txt.startswith("q,"):
                ex = (f"  exact "
                      f"{0.5 * float(np.abs(pb['q'] - pb['pstar']).sum()):.4f}"
                      f" / {exact_mh_ctv(pb, 0, lab):.4f}")
            print(f"    {lab_txt:<36} {cost:4d} "
                  f"{tvs.mean():10.4f}+-{tvs.std(ddof=1):<7.4f}"
                  f"{ctvs.mean():14.4f}+-{ctvs.std(ddof=1):<7.4f}{ex}")
        fr = np.array([_floor_tv(pb, a.runs, np.random.default_rng(900 + r))
                       for r in range(a.reps)])
        fc = []
        for r in range(a.reps):
            _, c = run_method(
                lambda m, rr: np.searchsorted(
                    np.cumsum(pb["pstar"]), rr.random(m)).clip(0, pb["S"] - 1),
                pb, a.runs, a.chunk, np.random.default_rng(900 + r), lab,
                a.bins)
            fc.append(c)
        fc = np.asarray(fc)
        print(f"    {'empirical-distribution bias':<36} {'':>4} "
              f"{fr.mean():10.4f}+-{fr.std(ddof=1):<7.4f}"
              f"{fc.mean():14.4f}+-{fc.std(ddof=1):<7.4f}"
              f"  (exact p*-sample of the same size)")
        print(f"    Every Monte Carlo entry above carries that upward bias; "
              f"it is not a\n    threshold, and rows separated by less than "
              f"it are not resolved here.\n")

        # ---- budget sensitivity ------------------------------------------
        print(f"    Budget sensitivity (coarse TV, same {a.reps} x "
              f"{a.runs:,} design). The 9-decode ladder spends\n    "
              f"{init_tok}/{Bd * T} of its tokens on initialisation, so this "
              f"asks how much of its\n    standing is the budget rather than "
              f"the method.")
        print(f"    {'method':<36} " + "".join(
            f"{('budget %d' % b):>16}" for b in (9, 18, 36)))
        for lab_txt, mk in (
                ("MH, k = budget-1", lambda b: (
                    lambda m, r: draw_mh(pb, m, b - 1, r))),
                ("same-space RE, 3 betas", lambda b: (
                    lambda m, r: draw_re(pb, m, [1.0, 0.5, 0.0],
                                         b // 3 - 1, r))),
                ("length-space RE, B=2", lambda b: (
                    lambda m, r: draw_lre(
                        pb, m, B, lre_pairs_for_budget(T, B, b)[0], r)))):
            cells = []
            for b in (9, 18, 36):
                v = []
                for r in range(a.reps):
                    _, c = run_method(mk(b), pb, a.runs, a.chunk, rng, lab,
                                      a.bins)
                    v.append(c)
                v = np.asarray(v)
                cells.append(f"{v.mean():8.4f}+-{v.std(ddof=1):<6.4f}")
            print(f"    {lab_txt:<36} " + "".join(f"{c:>16}" for c in cells))
        print()


if __name__ == "__main__":
    main()
