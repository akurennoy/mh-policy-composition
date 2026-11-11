import math
import numpy as np

MAX_T = 16


def label_bias(b):
    if not 0 < b <= 1:
        raise ValueError("b must satisfy 0 < b <= 1")
    return (1 - math.sqrt(1 - b * b)) / 2


def _log_binom_pmf(N, p):
    k = np.arange(N + 1)
    if p <= 0:
        out = np.full(N + 1, -np.inf)
        out[0] = 0.0
        return out
    if p >= 1:
        out = np.full(N + 1, -np.inf)
        out[N] = 0.0
        return out
    lc = np.array([math.lgamma(N + 1) - math.lgamma(i + 1) - math.lgamma(N - i + 1) for i in k])
    return lc + k * math.log(p) + (N - k) * math.log1p(-p)


def level_log_q(N, a):
    return _log_binom_pmf(N, 1 - a)


def level_log_w(N, b):
    return np.arange(N + 1) * math.log(b)


def level_log_target(N, a, b):
    return _log_binom_pmf(N, (1 - a) * b / (a + (1 - a) * b))


def _positions(N, order):
    if order == "early":
        return [2 * j for j in range(N)], [2 * j + 1 for j in range(N)]
    if order == "delayed":
        return list(range(N)), [N + j for j in range(N)]
    raise ValueError("order must be 'early' or 'delayed'")


def build_module_problem(N, a, b, order, pad=0):
    T = 2 * N + pad
    if T > MAX_T:
        raise ValueError(f"T={T} exceeds the enumeration limit {MAX_T}")
    jpos, lpos = _positions(N, order)
    t = label_bias(b)
    with np.errstate(divide="ignore"):
        branch = np.log([a, 1 - a])
        uniform = np.log([0.5, 0.5])
        pi1_bad, pi2_bad = np.log([t, 1 - t]), np.log([1 - t, t])
        pad_row = np.log([1.0, 0.0])

    V = 2
    offsets = [(V ** l - 1) // (V - 1) for l in range(T + 1)]
    P = offsets[T]
    logg = np.zeros((P, V))
    label_of = {l: j for j, l in enumerate(lpos)}
    for d in range(T):
        p = np.arange(V ** d, dtype=np.int64)
        if d in jpos:
            rows = np.broadcast_to(branch, (len(p), V))
            lg = 0.5 * rows + 0.5 * rows
        elif d in label_of:
            jbit = (p >> (d - 1 - jpos[label_of[d]])) & 1
            lg = np.where(jbit[:, None] == 1, 0.5 * pi1_bad + 0.5 * pi2_bad, uniform)
        else:
            lg = np.broadcast_to(0.5 * pad_row + 0.5 * pad_row, (len(p), V))
        logg[offsets[d]:offsets[d + 1]] = lg
    logzloc = np.logaddexp.reduce(logg, axis=1)
    logqloc = logg - logzloc[:, None]

    S = V ** T
    idx = np.arange(S, dtype=np.int64)
    logq = np.zeros(S)
    lrho = np.zeros(S)
    logptilde = np.zeros(S)
    for d in range(1, T + 1):
        node = offsets[d - 1] + idx // V ** (T - d + 1)
        dig = (idx // V ** (T - d)) % V
        logq += logqloc[node, dig]
        lrho += logzloc[node]
        logptilde += logg[node, dig]
    logpstar = logptilde - np.logaddexp.reduce(logptilde)
    pstar = np.exp(logpstar)

    bad_count = np.zeros(S, dtype=np.int64)
    branch_cell = np.zeros(S, dtype=np.int64)
    for j, pos in enumerate(jpos):
        bit = (idx >> (T - 1 - pos)) & 1
        bad_count += bit
        branch_cell |= bit << j

    return dict(offsets=offsets, logqloc=logqloc, logzloc=logzloc, V=V, T=T, S=S,
                q=np.exp(logq), lrho=lrho, logpstar=logpstar, pstar=pstar,
                target_cdf=np.cumsum(pstar), bad_count=bad_count, branch_cell=branch_cell)


_CHUNK_ELEMS = 4_000_000


def _lse(x, axis):
    mx = np.max(x, axis=axis, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(mx, axis=axis) + np.log(np.sum(np.exp(x - mx), axis=axis))


def _log_matmul(A, B):
    out = np.empty((A.shape[0], B.shape[1]))
    step = max(1, _CHUNK_ELEMS // (B.shape[0] * B.shape[1]))
    for i in range(0, A.shape[0], step):
        out[i:i + step] = _lse(A[i:i + step, :, None] + B[None, :, :], axis=1)
    return out


def _constant(log_w):
    return np.max(log_w) == np.min(log_w)


class MHLevels:
    def __init__(self, log_q, log_w):
        self.log_q = np.asarray(log_q, dtype=np.float64)
        lw = np.asarray(log_w, dtype=np.float64)
        if not np.all(np.isfinite(lw)):
            raise ValueError("log_w must be finite")
        self.log_w = lw
        lq = self.log_q - np.logaddexp.reduce(self.log_q)
        D = lw[None, :] - lw[:, None]
        logP = lq[None, :] + np.minimum(D, 0.0)
        with np.errstate(divide="ignore"):
            rej_terms = np.where(D < 0, lq[None, :] + np.log(-np.expm1(np.minimum(D, 0.0))), -np.inf)
        idx = np.arange(len(lq))
        logP[idx, idx] = np.logaddexp(lq, _lse(rej_terms, axis=1))
        assert np.max(np.abs(_lse(logP, axis=1))) < 1e-12
        self._powers = [logP]

    def _power(self, r):
        while len(self._powers) <= r:
            P = self._powers[-1]
            # Each squaring doubles row-mass rounding (~5e-10 by 2^20); P^n is stochastic, so renormalise.
            P2 = _log_matmul(P, P)
            self._powers.append(P2 - _lse(P2, axis=1)[:, None])
        return self._powers[r]

    def log_law(self, candidates):
        if candidates < 1:
            raise ValueError("candidates must be >= 1")
        if candidates == 1 or _constant(self.log_w):
            return self.log_q.copy()
        v = self.log_q - np.logaddexp.reduce(self.log_q)
        n, r = candidates - 1, 0
        while n:
            if n & 1:
                v = _log_matmul(v[None, :], self._power(r))[0]
            n >>= 1
            r += 1
        return v


def _log_phi(u, lq, w):
    s = np.exp(u)[:, None]
    c = np.sum(np.exp(lq)[None, :] * -np.expm1(-s * w[None, :]), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        small = np.log1p(-np.minimum(c, 0.5))
        large = _lse(lq[None, :] - s * w[None, :], axis=1)
    return np.where(c <= 0.5, small, large)


def _sir_trapezoid(lq, lw, M, lo, hi, h):
    n = int(math.ceil((hi - lo) / h))
    h = (hi - lo) / n
    w = np.exp(lw)
    base = math.log(M) + lq + lw
    acc = np.full(len(lq), -np.inf)
    step = max(1, _CHUNK_ELEMS // len(lq))
    for i0 in range(0, n + 1, step):
        k = np.arange(i0, min(i0 + step, n + 1))
        u = lo + k * h
        lwt = np.where((k == 0) | (k == n), math.log(h / 2), math.log(h))
        lf = (base[None, :] + (u + lwt)[:, None] - np.exp(u)[:, None] * w[None, :]
              + (M - 1) * _log_phi(u, lq, w)[:, None])
        acc = np.logaddexp(acc, _lse(lf, axis=0))
    return acc


def log_sir_level_law(log_q, log_w, candidates):
    log_q = np.asarray(log_q, dtype=np.float64)
    lw = np.asarray(log_w, dtype=np.float64)
    if candidates < 1:
        raise ValueError("candidates must be >= 1")
    if not np.all(np.isfinite(lw)):
        raise ValueError("log_w must be finite")
    if candidates == 1 or _constant(lw):
        return log_q.copy()
    M = candidates
    lq = log_q - np.logaddexp.reduce(log_q)
    lw = lw - lw.max()
    lo, hi = -40.0 - math.log(M), math.log(80.0) - lw.min()
    live = log_q > -700
    h = 0.02
    prev = _sir_trapezoid(lq, lw, M, lo, hi, h)
    while True:
        h /= 2
        cur = _sir_trapezoid(lq, lw, M, lo, hi, h)
        if np.max(np.abs(cur[live] - prev[live])) <= 1e-9:
            break
        if h <= 0.0025:
            raise ArithmeticError("SIR level-law quadrature did not converge")
        prev = cur
    tot = np.logaddexp.reduce(cur)
    assert abs(math.expm1(tot)) <= 1e-8, tot
    return cur - tot


def level_divergences(log_mu, log_p):
    lm = np.asarray(log_mu, dtype=np.float64)
    lp = np.asarray(log_p, dtype=np.float64)
    mu, p = np.exp(lm), np.exp(lp)
    pos_mu, pos_p = mu > 0, p > 0
    if np.any(pos_mu & ~pos_p):
        kl_mt = math.inf
    else:
        kl_mt = float(np.sum(mu[pos_mu] * (lm[pos_mu] - lp[pos_mu])))
    if np.any(pos_p & ~pos_mu):
        kl_tm = math.inf
    else:
        kl_tm = float(np.sum(p[pos_p] * (lp[pos_p] - lm[pos_p])))
    return dict(kl_method_to_target=kl_mt, kl_target_to_method=kl_tm,
                tv=float(0.5 * np.sum(np.abs(mu - p))))
