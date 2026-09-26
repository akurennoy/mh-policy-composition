"""TIER 1: He et al. (2026) Algorithms 1 and 2, implemented and verified
exactly on an enumerable variable-length problem.

The paper's earlier matched-compute appendix used a FIXED-LENGTH toy and a
same-space tempered replica exchange.  Neither matches He et al.  This module
implements their two algorithms as published and checks them against exact
enumeration before anything is claimed:

  Algorithm 1 (SMC), chunked, with their EOS rule: a particle that emits EOS
  stops being extended and stays in the pool while the others evolve.  The
  incremental weight for a chunk is their Eq. (21) specialised to the weighted
  geometric mean, G = prod_tau z(h_tau).

  Algorithm 2 (RE), chunked, replicas at lengths n_m = mB in DIFFERENT prefix
  spaces.  The move truncates the longer state and extends the shorter by a
  fresh chunk from q, accepting on their Eq. (25) -- which contains BOTH the
  forward proposal factor q(x_i|<i) and the reverse factor q(y_i|<i).  Their
  EOS rule: truncate after an accepted chunk containing EOS, and keep
  extending the final chunk until EOS when the ladder's nominal length N is
  shorter than the hard cap.

The state space is variable length: every EOS-terminated string of length <= T,
plus the cap-truncated strings of length exactly T.  Nothing here is
fixed-length.

WHAT IS VERIFIED (all to machine precision, before any timing or comparison):
  * q normalises to 1 over the response space, and every chunk kernel
    normalises to 1 over its own chunk set;
  * the SMC incremental weight equals gamma(x_{0:n_m}) B / (gamma(x_{0:n_{m-1}}) F)
    for every reachable state and chunk, i.e. the telescoped form equals the
    definition;
  * EVERY adjacent exchange ratio equals the Eq. (25) form built directly from
    the two prefix targets and the forward/reverse proposal densities;
  * each edge kernel satisfies detailed balance against the product target,
    the composed odd/even sweep leaves it invariant, and the top replica's
    marginal under that invariant law is exactly p*.

EXACT LAWS.  TV and KL to p* are computed exactly wherever an exact law
exists: q, independence MH (kernel iteration), SIR (a Laplace-transform
quadrature that needs no Monte Carlo), He-RE (iterating the joint ladder
kernel), and same-space tempered RE (iterating its joint kernel).  Only SMC
with intermediate resampling has no closed form; it is estimated with
replicates and its empirical-distribution bias is reported.

COST.  Everything is charged in ACTUAL model-token evaluations -- one per
per-prefix conditional evaluation of the m policies -- measured, not assumed,
because with variable-length outputs every method's cost is random.  RE is
charged for initialising all prefix replicas, which He et al.'s own budget
statement (RE iterations = twice SMC particles) does not include; both
accountings are reported.

    python scripts/exp58_he_enumerable.py --verify
    python scripts/exp58_he_enumerable.py --compare
"""
import argparse
import math
import os
import sys
from functools import lru_cache

import numpy as np



# ==========================================================================
# 1. the enumerable variable-length problem
# ==========================================================================
class Toy:
    """m random autoregressive policies over V_cont continuation tokens plus
    EOS, with a hard cap of T generated tokens.

    Nodes are non-terminated prefixes of length 0..T-1; a node has a
    conditional over V = V_cont + 1 symbols, the last of which is EOS.
    Emitting EOS terminates; reaching length T without EOS is a cap-truncated
    response.  Both are complete responses and both are in the target's
    support.
    """

    def __init__(self, V_cont=2, T=6, m=3, alpha=0.5, seed=0,
                 logg=None):
        self.Vc, self.T, self.m, self.alpha = V_cont, T, m, alpha
        V = V_cont + 1
        self.V, self.EOS = V, V_cont
        rng = np.random.default_rng(seed)

        # nodes: every non-terminated prefix of length 0..T-1
        self.nodes = []                       # list of tuples
        self.node_id = {}
        frontier = [()]
        for _ in range(T):
            for pref in frontier:
                self.node_id[pref] = len(self.nodes)
                self.nodes.append(pref)
            frontier = [pref + (v,) for pref in frontier for v in range(V_cont)]
        P = len(self.nodes)

        if logg is None:
            w = rng.dirichlet(np.ones(m))
            probs = rng.dirichlet(np.full(V, alpha), size=(m, P))
            logpi = np.log(np.clip(probs, 1e-300, None))
            logg = np.tensordot(w, logpi, axes=(0, 0))           # (P, V)
        else:
            logg = np.asarray(logg, float)
            assert logg.shape == (P, V), (logg.shape, (P, V))
            w = None
        self.logg = logg
        self.logz = np.logaddexp.reduce(self.logg, axis=1)       # (P,)
        self.logq = self.logg - self.logz[:, None]
        self.w = w

        # child table: child[node, v] >= 0 is a node id; < 0 encodes -(state+1)
        self.child = np.full((P, V), -1, dtype=np.int64)
        self.states = []                       # list of (tuple, terminated)
        self.state_id = {}

        def add_state(seq, term):
            self.state_id[seq] = len(self.states)
            self.states.append((seq, term))
            return len(self.states) - 1

        for nid, pref in enumerate(self.nodes):
            for v in range(V):
                if v == self.EOS:
                    seq = pref + (self.EOS,)
                    self.child[nid, v] = -(add_state(seq, True) + 1)
                else:
                    seq = pref + (v,)
                    if len(seq) == T:                 # cap-truncated response
                        self.child[nid, v] = -(add_state(seq, False) + 1)
                    else:
                        self.child[nid, v] = self.node_id[seq]
        self.S = len(self.states)

        # exact q, gamma, rho over the response space
        self.logq_y = np.zeros(self.S)
        self.lrho_y = np.zeros(self.S)
        self.length = np.zeros(self.S, dtype=np.int64)
        for sid, (seq, _) in enumerate(self.states):
            lq = lr = 0.0
            pref = ()
            for tok in seq:
                nid = self.node_id[pref]
                lq += self.logq[nid, tok]
                lr += self.logz[nid]
                pref = pref + (tok,)
            self.logq_y[sid] = lq
            self.lrho_y[sid] = lr
            self.length[sid] = len(seq)
        self.q = np.exp(self.logq_y)
        self.rho = np.exp(self.lrho_y)
        self.logZ = float(np.log(self.q @ self.rho))
        self.pstar = self.q * self.rho / (self.q @ self.rho)
        self.mean_len_q = float(self.q @ self.length)
        self.mean_len_p = float(self.pstar @ self.length)

    # -- level (prefix) spaces --------------------------------------------
    @lru_cache(maxsize=None)
    def level(self, n):
        """States of the replica at nominal length n: terminated sequences of
        length <= n, plus unterminated prefixes of length exactly n.  At
        n >= T this is the full response space."""
        out = []
        for seq, term in self.states:
            if term and len(seq) <= n:
                out.append((seq, True))
        if n < self.T:
            for pref in self.nodes:
                if len(pref) == n:
                    out.append((pref, False))
        else:
            for seq, term in self.states:
                if not term:
                    out.append((seq, False))
        idx = {s: i for i, s in enumerate(out)}
        lg = np.zeros(len(out))
        for i, (seq, _) in enumerate(out):
            v = 0.0
            pref = ()
            for tok in seq:
                v += self.logg[self.node_id[pref], tok]
                pref = pref + (tok,)
            lg[i] = v
        return out, idx, lg          # states, index, log gamma

    # -- chunk kernel ------------------------------------------------------
    @lru_cache(maxsize=None)
    def chunks(self, a, B, to_cap):
        """Support and log-probabilities of the chunk kernel from state `a`.

        `a` is (seq, terminated).  A terminated state extends by the empty
        chunk with probability 1.  Otherwise tokens are drawn from q until B
        of them are taken, or EOS is emitted, or -- when `to_cap` (the top
        edge under He's 'keep extending until EOS' rule) -- until EOS or the
        hard cap.  Returns [(chunk, logprob, log G)], log G = sum of log z.
        """
        seq, term = a
        if term or len(seq) >= self.T:
            return [((), 0.0, 0.0)]
        out = []
        limit = self.T - len(seq) if to_cap else min(B, self.T - len(seq))
        stack = [((), 0.0, 0.0)]
        while stack:
            c, lp, lg = stack.pop()
            pref = seq + c
            if len(c) == limit or len(pref) >= self.T:
                out.append((c, lp, lg))
                continue
            nid = self.node_id[pref]
            for v in range(self.V):
                lp2, lg2 = lp + self.logq[nid, v], lg + self.logz[nid]
                if v == self.EOS:
                    out.append((c + (v,), lp2, lg2))
                else:
                    stack.append((c + (v,), lp2, lg2))
        return out

    def truncate(self, y, n):
        """He's Algorithm 2 line 7: remove the trailing chunk, i.e. keep the
        first n tokens.  Returns (state, chunk)."""
        seq, term = y
        if len(seq) <= n:
            return (seq, term), ()
        return (seq[:n], False), seq[n:]


# ==========================================================================
# 2. a minimal sparse operator (no scipy: the supplement stays numpy-only)
# ==========================================================================
class Edge:
    """The He-RE move on one adjacent pair, as a sparse operator.

    Rows and columns index the pair state (x, y) as x * nhi + y.  `apply`
    acts on the FULL ladder joint by global index arithmetic, so the pair
    kernel is never densified.
    """

    def __init__(self, src, dst, val, nlo, nhi):
        self.src, self.dst, self.val = src, dst, val
        self.nlo, self.nhi, self.n = nlo, nhi, nlo * nhi
        self._agg()

    def _agg(self):
        key = self.src * self.n + self.dst
        o = np.argsort(key, kind="stable")
        key, val = key[o], self.val[o]
        uk, inv = np.unique(key, return_inverse=True)
        self.ukey = uk
        self.uval = np.bincount(inv, weights=val, minlength=len(uk))
        self.usrc, self.udst = uk // self.n, uk % self.n

    def row_sums(self):
        return np.bincount(self.usrc, weights=self.uval, minlength=self.n)

    def detailed_balance(self, pi):
        f = pi[self.usrc] * self.uval
        rkey = self.udst * self.n + self.usrc
        o = np.argsort(rkey, kind="stable")
        # every (i,j) with mass must have (j,i) present with equal flux
        if not np.array_equal(rkey[o], self.ukey):
            return np.inf
        return float(np.abs(f - f[o]).max())

    def stationary_residual(self, pi):
        out = np.bincount(self.udst, weights=self.uval * pi[self.usrc],
                          minlength=self.n)
        return float(np.abs(out - pi).max())

    def apply(self, vec, sizes, e, block=200_000):
        """vec is the flat ladder joint; e is this edge's upper axis."""
        stride = np.ones(len(sizes), dtype=np.int64)
        for i in range(len(sizes) - 2, -1, -1):
            stride[i] = stride[i + 1] * sizes[i + 1]
        slo, shi = stride[e - 1], stride[e]
        grid = _outer_grid(sizes, e - 1, e, stride)
        out = np.zeros_like(vec)
        so = self.usrc // self.nhi * slo + self.usrc % self.nhi * shi
        do = self.udst // self.nhi * slo + self.udst % self.nhi * shi
        for i in range(0, len(self.uval), block):
            j = slice(i, i + block)
            srcs = grid[None, :] + so[j][:, None]
            dsts = grid[None, :] + do[j][:, None]
            w = self.uval[j][:, None] * vec[srcs]
            out += np.bincount(dsts.ravel(), weights=w.ravel(),
                               minlength=vec.size)
        return out


def _outer_grid(sizes, i, j, stride):
    """All flat indices whose axes i and j are zero."""
    idx = np.zeros(1, dtype=np.int64)
    for k, n in enumerate(sizes):
        if k in (i, j):
            continue
        idx = (idx[:, None] + np.arange(n, dtype=np.int64)[None, :]
               * stride[k]).ravel()
    return idx


# ==========================================================================
# 3. exact verification
# ==========================================================================
def ladder(toy, B, N):
    """He's levels n_m = mB, with the TOP level the full response space: when
    the ladder's nominal length N is shorter than the hard cap, the final
    chunk keeps extending until EOS, which is their rule."""
    M = N // B
    lens = [i * B for i in range(M)] + [toy.T]
    return lens


def verify(toy, B=2, N=None, verbose=True):
    ok = True
    N = toy.T if N is None else N
    assert N % B == 0
    lens = ladder(toy, B, N)
    M = len(lens) - 1
    if verbose:
        print(f"\n--- V_cont={toy.Vc} T={toy.T} m={toy.m} B={B} N={N}: "
              f"{toy.S} complete responses, levels {lens} ---")

    e = abs(toy.q.sum() - 1.0)
    if verbose:
        print(f"  [a] |sum_y q(y) - 1|                        = {e:.2e}")
    ok &= e < 1e-12

    worst_b = worst_c = worst_d = 0.0
    for mi in range(1, M + 1):
        to_cap = (lens[mi] >= toy.T)
        sts_lo, idx_lo, lg_lo = toy.level(lens[mi - 1])
        sts_hi, idx_hi, lg_hi = toy.level(lens[mi])
        kap = {}
        for a in sts_lo:
            ch = toy.chunks(a, B, to_cap)
            kap[a] = {c: lp for c, lp, _ in ch}
            worst_b = max(worst_b,
                          abs(sum(math.exp(lp) for _, lp, _ in ch) - 1.0))
            for c, lp, lG in ch:
                nxt = _extend(toy, a, c)
                defn = lg_hi[idx_hi[nxt]] - lg_lo[idx_lo[a]] - lp
                worst_c = max(worst_c, abs(defn - lG))
        for x in sts_lo:
            for y in sts_hi:
                ym, d = toy.truncate(y, lens[mi - 1])
                lG_d = lg_hi[idx_hi[y]] - lg_lo[idx_lo[ym]] - kap[ym][d]
                for c, lp_c, lG_c in toy.chunks(x, B, to_cap):
                    xc = _extend(toy, x, c)
                    direct = ((lg_lo[idx_lo[ym]] + lg_hi[idx_hi[xc]]
                               + kap[ym][d])
                              - (lg_lo[idx_lo[x]] + lg_hi[idx_hi[y]] + lp_c))
                    worst_d = max(worst_d, abs((lG_c - lG_d) - direct))
    if verbose:
        print(f"  [b] max |sum_c kappa(c|a) - 1|              = {worst_b:.2e}")
        print(f"  [c] max |log G telescoped - log G defined|  = {worst_c:.2e}")
        print(f"  [d] max |log alpha telescoped - log Eq.25|  = {worst_d:.2e}")
    ok &= worst_b < 1e-12 and worst_c < 1e-9 and worst_d < 1e-9

    sizes = [len(toy.level(n)[0]) for n in lens]
    edges = {}
    for mi in range(1, M + 1):
        E, pi = edge_kernel(toy, lens, mi, B)
        edges[mi] = E
        rs = float(np.abs(E.row_sums() - 1).max())
        db = E.detailed_balance(pi)
        st = E.stationary_residual(pi)
        if verbose:
            print(f"  [e] edge {lens[mi-1]:2d} <-> {lens[mi]:2d}  pair states "
                  f"{E.n:8d}  rows {rs:.1e}  detailed balance {db:.1e}  "
                  f"|piK-pi| {st:.1e}")
        ok &= rs < 1e-12 and db < 1e-13 and st < 1e-13

    pis = []
    for n in lens:
        _, _, lg = toy.level(n)
        g = np.exp(lg - lg.max()); g /= g.sum()
        pis.append(g)
    joint = pis[0]
    for g in pis[1:]:
        joint = np.multiply.outer(joint, g)
    joint = joint.ravel()
    out = joint.copy()
    for mi in ([e for e in range(1, M + 1) if e % 2 == 1]
               + [e for e in range(1, M + 1) if e % 2 == 0]):
        out = edges[mi].apply(out, sizes, mi)   # both parities = one sweep
    err = float(np.abs(out - joint).max())
    marg = joint.reshape(-1, sizes[-1]).sum(axis=0)
    sts, _, _ = toy.level(lens[-1])
    p = np.array([toy.pstar[toy.state_id[s[0]]] for s in sts])
    tv = 0.5 * float(np.abs(marg - p).sum())
    if verbose:
        print(f"  [f] |pi K_sweep - pi| over the whole ladder = {err:.1e}")
        print(f"  [g] TV(top marginal of pi, p*)              = {tv:.1e}")
        print(f"  -> {'PASS' if ok and err < 1e-12 and tv < 1e-12 else 'FAIL'}")
    return ok and err < 1e-12 and tv < 1e-12


def _extend(toy, a, c):
    """Append a chunk.  A state is terminated iff its last token is EOS;
    reaching the cap without EOS is a cap-truncated response."""
    seq, term = a
    if not c:
        return a
    return (seq + c, c[-1] == toy.EOS)


_EK = {}


def edge_kernel(toy, lens, mi, B):
    key = (id(toy), tuple(lens), mi, B)
    if key in _EK:
        return _EK[key]
    to_cap = (lens[mi] >= toy.T)
    sts_lo, idx_lo, lg_lo = toy.level(lens[mi - 1])
    sts_hi, idx_hi, lg_hi = toy.level(lens[mi])
    nlo, nhi = len(sts_lo), len(sts_hi)
    glo = np.exp(lg_lo - lg_lo.max()); glo /= glo.sum()
    ghi = np.exp(lg_hi - lg_hi.max()); ghi /= ghi.sum()
    pi = np.outer(glo, ghi).ravel()
    kap = {a: {c: lp for c, lp, _ in toy.chunks(a, B, to_cap)} for a in sts_lo}
    chunk = {a: toy.chunks(a, B, to_cap) for a in sts_lo}
    src, dst, val = [], [], []
    for xi, x in enumerate(sts_lo):
        for yi, y in enumerate(sts_hi):
            s = xi * nhi + yi
            ym, d = toy.truncate(y, lens[mi - 1])
            lG_d = lg_hi[yi] - lg_lo[idx_lo[ym]] - kap[ym][d]
            stay = 0.0
            for c, lp_c, lG_c in chunk[x]:
                pr = math.exp(lp_c)
                acc = min(1.0, math.exp(lG_c - lG_d))
                src.append(s)
                dst.append(idx_lo[ym] * nhi + idx_hi[_extend(toy, x, c)])
                val.append(pr * acc)
                stay += pr * (1.0 - acc)
            src.append(s); dst.append(s); val.append(stay)
    E = Edge(np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64),
             np.array(val, dtype=np.float64), nlo, nhi)
    _EK[key] = (E, pi)
    return E, pi


# ==========================================================================
# 4. exact laws, measured costs
# ==========================================================================
def level_q(toy, n):
    """Law of the level-n replica under a single q draw (the initialisation
    law), and the tokens that draw costs."""
    sts, idx, _ = toy.level(n)
    pr = np.zeros(len(sts))
    tok = np.zeros(len(sts))
    for i, (seq, _) in enumerate(sts):
        lq, pref = 0.0, ()
        for t in seq:
            lq += toy.logq[toy.node_id[pref], t]
            pref = pref + (t,)
        pr[i] = math.exp(lq)
        tok[i] = len(seq)
    return pr, tok


def tv_kl(mu, p):
    mu = np.asarray(mu, float)
    tv = 0.5 * float(np.abs(mu - p).sum())
    m = mu > 0
    kl = float(np.sum(mu[m] * (np.log(mu[m]) - np.log(p[m]))))
    return tv, kl


def mh_exact(toy, ks):
    """Independence MH: exact k-step law by iterating the kernel.  Cost is
    (k+1) q-draws, each of random length, so the expected token count is
    (k+1) E_q[T]."""
    lr = toy.lrho_y
    P = np.exp(np.minimum(0.0, lr[None, :] - lr[:, None])) * toy.q[None, :]
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, 1.0 - P.sum(axis=1))
    mu = toy.q.copy()
    out, kmax = {}, max(ks)
    for k in range(kmax + 1):
        if k in ks:
            tv, kl = tv_kl(mu, toy.pstar)
            out[k] = ((k + 1) * toy.mean_len_q, tv, kl)
        mu = mu @ P
    return out


def sir_exact(toy, Ns):
    """(expected tokens, TV, KL) for SIR at each candidate count."""
    out = {}
    for N in Ns:
        law = sir_law(toy, N)
        out[N] = (N * toy.mean_len_q, *tv_kl(law, toy.pstar))
    return out


def re_exact(toy, B, N, sweeps, init="independent", record=None):
    """He Algorithm 2: the EXACT law of the top replica after each sweep, by
    iterating the joint ladder kernel, together with the EXACT expected token
    cost (initialisation plus every chunk actually proposed)."""
    lens = ladder(toy, B, N)
    M = len(lens) - 1
    sizes = [len(toy.level(n)[0]) for n in lens]
    edges = {mi: edge_kernel(toy, lens, mi, B)[0] for mi in range(1, M + 1)}

    # expected chunk length from each lower state, per edge
    explen = {}
    for mi in range(1, M + 1):
        to_cap = (lens[mi] >= toy.T)
        sts, _, _ = toy.level(lens[mi - 1])
        explen[mi] = np.array([sum(math.exp(lp) * len(c)
                                   for c, lp, _ in toy.chunks(a, B, to_cap))
                               for a in sts])

    if init == "independent":
        joint, cost0 = None, 0.0
        for n in lens:
            pr, tok = level_q(toy, n)
            cost0 += float(pr @ tok)
            joint = pr if joint is None else np.multiply.outer(joint, pr)
        joint = joint.ravel()
    else:                                    # He's coupled init: one q draw
        joint = np.zeros(int(np.prod(sizes)))
        stride = np.ones(len(sizes), dtype=np.int64)
        for i in range(len(sizes) - 2, -1, -1):
            stride[i] = stride[i + 1] * sizes[i + 1]
        idxs = [toy.level(n)[1] for n in lens]
        for sid, (seq, term) in enumerate(toy.states):
            flat = 0
            for mi, n in enumerate(lens):
                st = (seq, term) if len(seq) <= n else (seq[:n], False)
                flat += idxs[mi][st] * stride[mi]
            joint[flat] += toy.q[sid]
        cost0 = toy.mean_len_q

    sts, _, _ = toy.level(lens[-1])
    p = np.array([toy.pstar[toy.state_id[s[0]]] for s in sts])
    record = record or sorted(set(sweeps))
    out, cost = {}, cost0
    if 0 in record:
        out[0] = (cost, *tv_kl(joint.reshape(-1, sizes[-1]).sum(axis=0), p))
    for s in range(1, max(record) + 1):
        # He Algorithm 2 line 4: iteration s sweeps ONE parity of edges,
        # m = 1,3,5,... when s is odd and m = 2,4,6,... when s is even
        order = [e for e in range(1, M + 1) if e % 2 == s % 2]
        for mi in order:
            marg = joint.reshape(int(np.prod(sizes[:mi - 1])), sizes[mi - 1],
                                 -1).sum(axis=(0, 2))
            cost += float(marg @ explen[mi])
            joint = edges[mi].apply(joint, sizes, mi)
        if s in record:
            out[s] = (cost,
                      *tv_kl(joint.reshape(-1, sizes[-1]).sum(axis=0), p))
    return out


# ==========================================================================
# 5. SMC (Algorithm 1) -- no closed form, Monte Carlo with replicates
# ==========================================================================
def smc_he(toy, B, N, P, n_runs, rng, adaptive=False):
    """He Algorithm 1 with their EOS rule: a particle that emits EOS stops
    being extended and stays in the pool; the rest evolve.  Returns the
    returned-state ids and the total tokens generated per run."""
    lens = ladder(toy, B, N)
    M = len(lens) - 1
    node = np.zeros((n_runs, P), dtype=np.int64)        # >=0 live, else done
    done = np.zeros((n_runs, P), dtype=bool)
    sid = np.zeros((n_runs, P), dtype=np.int64)
    lw = np.zeros((n_runs, P))
    tokens = np.zeros(n_runs)
    qloc, zloc, child = toy.logq, toy.logz, toy.child
    for mi in range(1, M + 1):
        for _ in range(lens[mi] - lens[mi - 1]):
            live = ~done
            if not live.any():
                break
            nd = node[live]
            pr = np.exp(qloc[nd])
            u = rng.random((nd.shape[0], 1))
            tok = (np.cumsum(pr, axis=1) < u).sum(axis=1).clip(0, toy.V - 1)
            lwl = lw[live] + zloc[nd]
            nxt = child[nd, tok]
            finite_mask = nxt < 0
            nl = np.where(finite_mask, 0, nxt)
            sl = np.where(finite_mask, -nxt - 1, 0)
            node[live], lw[live] = nl, lwl
            d = done.copy(); d[live] = finite_mask;
            s2 = sid.copy(); s2[live] = np.where(finite_mask, sl, sid[live])
            sid, done = s2, d
            tokens += live.sum(axis=1)
        if mi < M:
            w = np.exp(lw - lw.max(axis=1, keepdims=True))
            w /= w.sum(axis=1, keepdims=True)
            if adaptive:
                hit = (1.0 / np.sum(w * w, axis=1)) < 0.5 * P
            else:
                hit = np.ones(n_runs, dtype=bool)
            if hit.any():
                c = np.cumsum(w, axis=1)
                u = rng.random((n_runs, P))
                pick = (c[:, None, :] < u[:, :, None]).sum(axis=2).clip(0, P - 1)
                keep = np.where(hit[:, None], pick,
                                np.arange(P)[None, :])
                node = np.take_along_axis(node, keep, axis=1)
                done = np.take_along_axis(done, keep, axis=1)
                sid = np.take_along_axis(sid, keep, axis=1)
                lw = np.where(hit[:, None], 0.0,
                              np.take_along_axis(lw, keep, axis=1))
    w = np.exp(lw - lw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    c = np.cumsum(w, axis=1)
    u = rng.random((n_runs, 1))
    pick = (c < u).sum(axis=1).clip(0, P - 1)
    return np.take_along_axis(sid, pick[:, None], axis=1)[:, 0], tokens


def smc_mc(toy, B, N, P, runs=200_000, reps=8, adaptive=False, seed=0):
    tvs, kls, toks = [], [], []
    for r in range(reps):
        rng = np.random.default_rng(1000 * seed + r)
        s, tk = smc_he(toy, B, N, P, runs, rng, adaptive=adaptive)
        mu = np.bincount(s, minlength=toy.S) / runs
        tv, kl = tv_kl(mu, toy.pstar)
        tvs.append(tv); kls.append(kl); toks.append(tk.mean())
    return (float(np.mean(toks)), float(np.mean(tvs)), float(np.std(tvs, ddof=1)),
            float(np.mean(kls)), float(np.std(kls, ddof=1)))


def floor_mc(toy, runs=200_000, reps=8, seed=999):
    tvs, kls = [], []
    cum = np.cumsum(toy.pstar)
    for r in range(reps):
        rng = np.random.default_rng(1000 * seed + r)
        s = np.searchsorted(cum, rng.random(runs)).clip(0, toy.S - 1)
        mu = np.bincount(s, minlength=toy.S) / runs
        tv, kl = tv_kl(mu, toy.pstar)
        tvs.append(tv); kls.append(kl)
    return float(np.mean(tvs)), float(np.mean(kls))


# ==========================================================================
# 6. Monte Carlo samplers, used to cross-validate every exact law
# ==========================================================================
def _edge_tables(toy, lens, mi, B):
    """Padded per-edge tables for vectorised sampling."""
    to_cap = (lens[mi] >= toy.T)
    sts_lo, idx_lo, lg_lo = toy.level(lens[mi - 1])
    sts_hi, idx_hi, lg_hi = toy.level(lens[mi])
    ch = [toy.chunks(a, B, to_cap) for a in sts_lo]
    mx = max(len(c) for c in ch)
    cum = np.zeros((len(sts_lo), mx))
    dst = np.zeros((len(sts_lo), mx), dtype=np.int64)
    lG = np.zeros((len(sts_lo), mx))
    ln = np.zeros((len(sts_lo), mx))
    for i, lst in enumerate(ch):
        pr = np.array([math.exp(lp) for _, lp, _ in lst])
        cum[i, :len(pr)] = np.cumsum(pr)
        cum[i, len(pr):] = 1.0
        for j, (c, _, g) in enumerate(lst):
            dst[i, j] = idx_hi[_extend(toy, sts_lo[i], c)]
            lG[i, j] = g
            ln[i, j] = len(c)
        dst[i, len(lst):] = dst[i, len(lst) - 1]
    tl = np.zeros(len(sts_hi), dtype=np.int64)
    tG = np.zeros(len(sts_hi))
    kap = {a: {c: lp for c, lp, _ in toy.chunks(a, B, to_cap)} for a in sts_lo}
    for j, y in enumerate(sts_hi):
        ym, d = toy.truncate(y, lens[mi - 1])
        tl[j] = idx_lo[ym]
        tG[j] = lg_hi[j] - lg_lo[idx_lo[ym]] - kap[ym][d]
    return cum, dst, lG, ln, tl, tG


def re_mc(toy, B, N, sweeps, n_runs, rng, init="independent"):
    """He Algorithm 2 by simulation.  Returns the top-replica state ids and
    the tokens generated per run."""
    lens = ladder(toy, B, N)
    M = len(lens) - 1
    tabs = {mi: _edge_tables(toy, lens, mi, B) for mi in range(1, M + 1)}
    idxs = [toy.level(n)[1] for n in lens]
    state = np.zeros((n_runs, M + 1), dtype=np.int64)
    tokens = np.zeros(n_runs)
    if init == "independent":
        for mi, n in enumerate(lens):
            pr, tok = level_q(toy, n)
            c = np.cumsum(pr); c[-1] = 1.0
            k = np.searchsorted(c, rng.random(n_runs))
            state[:, mi] = k
            tokens += tok[k]
    else:
        c = np.cumsum(toy.q); c[-1] = 1.0
        y = np.searchsorted(c, rng.random(n_runs))
        for mi, n in enumerate(lens):
            m = np.array([idxs[mi][(sq, tm) if len(sq) <= n else (sq[:n], False)]
                          for sq, tm in toy.states])
            state[:, mi] = m[y]
        tokens += toy.length[y]
    for s in range(1, sweeps + 1):
        # He Algorithm 2 line 4: iteration s sweeps ONE parity of edges,
        # m = 1,3,5,... when s is odd and m = 2,4,6,... when s is even
        order = [e for e in range(1, M + 1) if e % 2 == s % 2]
        for mi in order:
            cum, dst, lG, ln, tl, tG = tabs[mi]
            # copies: state[:, i] is a VIEW, and assigning to the lower
            # replica would otherwise change x before the upper is set
            x, y = state[:, mi - 1].copy(), state[:, mi].copy()
            u = rng.random((n_runs, 1))
            k = (cum[x] < u).sum(axis=1).clip(0, cum.shape[1] - 1)
            gx = lG[x, k]
            tokens += ln[x, k]
            acc = np.log(rng.random(n_runs)) <= gx - tG[y]
            state[:, mi - 1] = np.where(acc, tl[y], x)
            state[:, mi] = np.where(acc, dst[x, k], y)
    sts, _, _ = toy.level(lens[-1])
    sid = np.array([toy.state_id[t[0]] for t in sts])
    return sid[state[:, -1]], tokens


def mh_mc(toy, k, n_runs, rng):
    c = np.cumsum(toy.q); c[-1] = 1.0
    cur = np.searchsorted(c, rng.random(n_runs))
    tok = toy.length[cur].astype(float)
    for _ in range(k):
        prop = np.searchsorted(c, rng.random(n_runs))
        tok += toy.length[prop]
        a = np.log(rng.random(n_runs)) <= toy.lrho_y[prop] - toy.lrho_y[cur]
        cur = np.where(a, prop, cur)
    return cur, tok


def sir_mc(toy, N, n_runs, rng):
    c = np.cumsum(toy.q); c[-1] = 1.0
    idx = np.searchsorted(c, rng.random((n_runs, N)))
    lr = toy.lrho_y[idx]
    w = np.exp(lr - lr.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    cw = np.cumsum(w, axis=1)
    pick = (cw < rng.random((n_runs, 1))).sum(axis=1).clip(0, N - 1)
    return (np.take_along_axis(idx, pick[:, None], axis=1)[:, 0],
            toy.length[idx].sum(axis=1).astype(float))


def ssre_mc(toy, betas, sweeps, n_runs, rng):
    """The paper's earlier SAME-SPACE tempered replica exchange, kept only as
    a separately named ablation: replicas at q rho^beta on COMPLETE
    sequences.  Not He et al.'s algorithm."""
    L = len(betas)
    b = np.asarray(betas, float)
    c = np.cumsum(toy.q); c[-1] = 1.0
    cur = np.searchsorted(c, rng.random((n_runs, L)))
    tok = toy.length[cur].sum(axis=1).astype(float)
    for _ in range(sweeps):
        for i in range(L):
            prop = np.searchsorted(c, rng.random(n_runs))
            tok += toy.length[prop]
            a = (np.log(rng.random(n_runs))
                 <= b[i] * (toy.lrho_y[prop] - toy.lrho_y[cur[:, i]]))
            cur[:, i] = np.where(a, prop, cur[:, i])
        for i in range(L - 1):
            d = (b[i] - b[i + 1]) * (toy.lrho_y[cur[:, i + 1]]
                                     - toy.lrho_y[cur[:, i]])
            sw = np.log(rng.random(n_runs)) <= d
            x, y = cur[:, i].copy(), cur[:, i + 1].copy()
            cur[:, i] = np.where(sw, y, x)
            cur[:, i + 1] = np.where(sw, x, y)
    return cur[:, 0], tok


def cross_validate(toy, B=2, N=None, runs=400_000, seed=7):
    """Every exact law is checked against its own simulator."""
    N = toy.T if N is None else N
    rng = np.random.default_rng(seed)
    print(f"\n--- cross-validation of the exact laws "
          f"(V_cont={toy.Vc} T={toy.T} m={toy.m} B={B} N={N}, "
          f"{runs:,} runs) ---")
    fl_tv, _ = floor_mc(toy, runs=runs, reps=4)
    print(f"    empirical-distribution bias at this sample size: "
          f"TV {fl_tv:.4f}")
    ok = True
    for k in (1, 4):
        ex = mh_exact(toy, [k])[k]
        s, tk = mh_mc(toy, k, runs, rng)
        mu = np.bincount(s, minlength=toy.S) / runs
        d = _lawdist(toy, mu, mh_law(toy, k))
        print(f"    MH k={k:<2d}  |law_MC - law_exact|_TV = {d:.4f} "
              f"(bias {fl_tv:.4f});  tokens MC {tk.mean():7.3f} vs exact "
              f"{ex[0]:7.3f}")
        ok &= d < 4 * fl_tv and abs(tk.mean() - ex[0]) < 0.05
    for Nn in (4, 16):
        law = sir_law(toy, Nn)
        s, tk = sir_mc(toy, Nn, runs, rng)
        mu = np.bincount(s, minlength=toy.S) / runs
        d = _lawdist(toy, mu, law)
        ex = sir_exact(toy, [Nn])[Nn]
        print(f"    SIR N={Nn:<2d} |law_MC - law_exact|_TV = {d:.4f} "
              f"(bias {fl_tv:.4f});  tokens MC {tk.mean():7.3f} vs exact "
              f"{ex[0]:7.3f}")
        ok &= d < 4 * fl_tv and abs(tk.mean() - ex[0]) < 0.05
    for sw in (1, 6):
        ex = re_exact(toy, B, N, [sw])[sw]
        s, tk = re_mc(toy, B, N, sw, runs, rng)
        mu = np.bincount(s, minlength=toy.S) / runs
        d = 0.5 * float(np.abs(mu - re_law(toy, B, N, sw)).sum())
        print(f"    He-RE sweeps={sw:<2d} |law_MC - law_exact|_TV = {d:.4f} "
              f"(bias {fl_tv:.4f});  tokens MC {tk.mean():7.3f} vs exact "
              f"{ex[0]:7.3f}")
        ok &= d < 4 * fl_tv and abs(tk.mean() - ex[0]) < 0.15
    print(f"    -> {'PASS' if ok else 'FAIL'}")
    return ok


def _lawdist(toy, mu, law):
    return 0.5 * float(np.abs(mu - law).sum())


def mh_law(toy, k):
    lr = toy.lrho_y
    P = np.exp(np.minimum(0.0, lr[None, :] - lr[:, None])) * toy.q[None, :]
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, 1.0 - P.sum(axis=1))
    mu = toy.q.copy()
    for _ in range(k):
        mu = mu @ P
    return mu


def sir_law(toy, N, nodes=6000, check=True):
    """Exact SIR law by a Laplace-transform quadrature.

    P(y) = N q(y) rho(y) E[1/(rho(y)+S)], S the sum of N-1 i.i.d. rho draws,
    and E[1/(a+S)] = int_0^inf e^{-sa} phi(s)^{N-1} ds with
    phi(s) = E_q[e^{-s rho}].

    The integrand's scale is set by 1/((N-1) E[rho]) but its TAIL is set by
    1/((N-1) rho_min), and with a dispersed rho those differ by many orders of
    magnitude.  A uniform panel grid over [0, S_max] therefore under-resolves
    the peak completely -- which it did, silently, until the self-check below
    was added.  We integrate in log s instead, which resolves both ends, and
    verify against Monte Carlo.
    """
    if N == 1:
        return toy.q.copy()
    rho, q = toy.rho, toy.q
    rmin = max(float(rho.min()), 1e-300)
    rmean = float(q @ rho)
    lo = math.log(1e-10 / max(rmean * (N - 1), 1e-300))
    hi = math.log(80.0 / max(rmin * (N - 1), 1e-300))
    x20, w20 = np.polynomial.legendre.leggauss(20)
    panels = np.linspace(lo, hi, nodes // 20 + 1)
    xs = np.concatenate([0.5 * (b - a) * x20 + 0.5 * (b + a)
                         for a, b in zip(panels[:-1], panels[1:])])
    ws = np.concatenate([0.5 * (b - a) * w20
                         for a, b in zip(panels[:-1], panels[1:])])
    pts = np.exp(xs)
    jac = pts                                   # ds = s dx
    E = np.exp(-np.outer(pts, rho))
    phi = E @ q
    val = (ws * jac) @ (E * (phi ** (N - 1))[:, None])
    law = N * q * rho * val
    tot = law.sum()
    if check and not (0.99 < tot < 1.01):
        raise RuntimeError(f"SIR quadrature failed for N={N}: mass {tot:.4f}")
    return law / tot


def sir_selfcheck(toy, Ns=(2, 8, 32), runs=200_000, seed=3, tol=4.0):
    """The quadrature against simulation, so a silent failure cannot survive."""
    rng = np.random.default_rng(seed)
    fl = floor_mc(toy, runs=runs, reps=4)[0]
    worst = 0.0
    for N in Ns:
        law = sir_law(toy, N)
        s, _ = sir_mc(toy, N, runs, rng)
        mu = np.bincount(s, minlength=toy.S) / runs
        worst = max(worst, 0.5 * float(np.abs(mu - law).sum()))
    if worst > tol * fl:
        raise RuntimeError(f"SIR law disagrees with Monte Carlo: "
                           f"TV {worst:.4f} against a bias of {fl:.4f}")
    return worst, fl


def re_law(toy, B, N, sweeps):
    lens = ladder(toy, B, N)
    M = len(lens) - 1
    sizes = [len(toy.level(n)[0]) for n in lens]
    edges = {mi: edge_kernel(toy, lens, mi, B)[0] for mi in range(1, M + 1)}
    joint = None
    for n in lens:
        pr, _ = level_q(toy, n)
        joint = pr if joint is None else np.multiply.outer(joint, pr)
    joint = joint.ravel()
    for s in range(1, sweeps + 1):
        # He Algorithm 2 line 4: iteration s sweeps ONE parity of edges,
        # m = 1,3,5,... when s is odd and m = 2,4,6,... when s is even
        order = [e for e in range(1, M + 1) if e % 2 == s % 2]
        for mi in order:
            joint = edges[mi].apply(joint, sizes, mi)
    marg = joint.reshape(-1, sizes[-1]).sum(axis=0)
    sts, _, _ = toy.level(lens[-1])
    out = np.zeros(toy.S)
    for i, st in enumerate(sts):
        out[toy.state_id[st[0]]] = marg[i]
    return out


# ==========================================================================
# 7. the comparison: exact TV and KL against ACTUAL model-token evaluations
# ==========================================================================
def compare(toy, B=2, N=None, runs=200_000, reps=8, seed=0,
            budgets=(4, 8, 16, 32, 64), verbose=True):
    N = toy.T if N is None else N
    L = toy.mean_len_q
    if verbose:
        print(f"\n=== V_cont={toy.Vc} T={toy.T} m={toy.m} alpha={toy.alpha} "
              f"B={B} N={N} ===")
        print(f"    {toy.S} complete responses; E_q[len] = {L:.3f} tokens, "
              f"E_p*[len] = {toy.mean_len_p:.3f}; log Z = {toy.logZ:.3f}")
    curves = {}

    curves["q, uncorrected"] = [(L, *tv_kl(toy.q, toy.pstar))]

    ks = [0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47, 63, 95, 127]
    mh = mh_exact(toy, ks)
    curves["MH (exact)"] = [mh[k] for k in ks]

    Ns = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    w, fl = sir_selfcheck(toy, runs=min(runs, 200_000))
    if verbose:
        print(f"    SIR quadrature self-check: worst |law - MC|_TV {w:.4f} "
              f"against an empirical-distribution bias of {fl:.4f}")
    sir = sir_exact(toy, Ns)
    curves["SIR (exact)"] = [sir[n] for n in Ns]

    it = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    for init, nm in (("independent", "He-RE, indep init (exact)"),
                     ("coupled", "He-RE, coupled init (exact)")):
        r = re_exact(toy, B, N, it, init=init)
        curves[nm] = [r[i] for i in it]

    Ps = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    for adap, nm in ((False, "He-SMC, resample/chunk (MC)"),
                     (True, "He-SMC, adaptive ESS<P/2 (MC)")):
        pts = []
        for P in Ps:
            r = max(20_000, min(runs, 6_400_000 // P))
            t, tv, tvs, kl, kls = smc_mc(toy, B, N, P, runs=r, reps=reps,
                                         adaptive=adap, seed=seed + P)
            pts.append((t, tv, kl, tvs, kls))
        curves[nm] = pts

    sw = [1, 2, 4, 8, 16, 32]
    pts = []
    for w in sw:
        tvs, kls, tks = [], [], []
        for r in range(reps):
            rng = np.random.default_rng(555 + 97 * r + w)
            sids, tk = ssre_mc(toy, [1.0, 0.5, 0.0], w, runs, rng)
            mu = np.bincount(sids, minlength=toy.S) / runs
            tv, kl = tv_kl(mu, toy.pstar)
            tvs.append(tv); kls.append(kl); tks.append(tk.mean())
        pts.append((float(np.mean(tks)), float(np.mean(tvs)),
                    float(np.mean(kls)), float(np.std(tvs, ddof=1)),
                    float(np.std(kls, ddof=1))))
    curves["same-space RE (MC, ablation)"] = pts

    ftv, fkl = floor_mc(toy, runs=runs, reps=reps)
    if verbose:
        print(f"    empirical-distribution bias of a Monte Carlo row at "
              f"{runs:,} runs: TV {ftv:.4f}, KL {fkl:.4f}\n")
        hdr = f"    {'method':<32}" + "".join(
            f"{('%d x E_q[len]' % b):>17}" for b in budgets)
        print(hdr)
        print(f"    {'':<32}" + "".join(f"{'TV / KL':>17}" for _ in budgets))
        for nm, pts in curves.items():
            cells = []
            for bud in budgets:
                cap = bud * L
                ok = [x for x in pts if x[0] <= cap * 1.0001]
                if not ok:
                    cells.append("--")
                    continue
                best = max(ok, key=lambda x: x[0])
                cells.append(f"{best[1]:.4f} / {best[2]:.3f}")
            print(f"    {nm:<32}" + "".join(f"{c:>17}" for c in cells))
        print(f"\n    Entries are the best setting of each method whose "
              f"EXPECTED token count fits\n    the budget; a budget of c "
              f"means c x E_q[len] = {L:.2f} model-token evaluations,\n"
              f"    counting every token any component policy is evaluated "
              f"on, including\n    replica initialisation.  '(exact)' rows "
              f"carry no Monte Carlo error at all.")
    return curves, L, (ftv, fkl)


def he_accounting(toy, B, N, it):
    """He et al. state that RE and SMC have the same budget when the RE
    iteration count is twice the particle count -- an accounting that omits
    replica initialisation.  This reports the RE curve under THAT convention
    as well, so the two are not confused."""
    r_ind = re_exact(toy, B, N, it, init="independent")
    r_cpl = re_exact(toy, B, N, it, init="coupled")
    init_ind = re_exact(toy, B, N, [0])[0][0]
    init_cpl = toy.mean_len_q
    return {i: (r_ind[i][0], r_ind[i][0] - init_ind, r_ind[i][1], r_ind[i][2],
                r_cpl[i][0], r_cpl[i][0] - init_cpl, r_cpl[i][1], r_cpl[i][2])
            for i in it}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--crossval", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--runs", type=int, default=400_000)
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    if a.compare:
        for (vc, T, m, B, N, al) in ((2, 6, 3, 2, 6, 0.5),
                                     (3, 6, 3, 2, 6, 0.5),
                                     (2, 8, 3, 2, 8, 0.2)):
            toy = Toy(V_cont=vc, T=T, m=m, alpha=al, seed=10 * vc + T + m)
            compare(toy, B=B, N=N, runs=a.runs, reps=a.reps)
        sys.exit(0)
    if a.crossval:
        ok = True
        for (vc, T, m, B, N) in ((2, 6, 3, 2, 6), (3, 4, 3, 2, 4),
                                 (2, 6, 3, 2, 4)):
            toy = Toy(V_cont=vc, T=T, m=m, alpha=0.5, seed=10 * vc + T + m)
            ok &= cross_validate(toy, B=B, N=N, runs=a.runs)
        print(f"\nCROSS-VALIDATION: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    if a.verify:
        allok = True
        for (vc, T, m, B, N) in ((2, 6, 3, 2, 6), (2, 6, 2, 3, 6),
                                 (3, 4, 3, 2, 4), (2, 8, 3, 2, 8),
                                 (2, 6, 3, 2, 4), (3, 6, 3, 2, 6)):
            toy = Toy(V_cont=vc, T=T, m=m, alpha=0.5, seed=10 * vc + T + m)
            allok &= verify(toy, B=B, N=N)
        print(f"\nTIER 1 VERIFICATION: {'PASS' if allok else 'FAIL'}")
        sys.exit(0 if allok else 1)
