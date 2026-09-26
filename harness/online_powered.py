"""Online chunked decoding for He et al.'s POWERED and ENTROPY-TILTED target.

Their MATH500/GPQA setting is one base model p, a proposal that is the
low-temperature sampler at tau, and a target p^alpha with alpha = 1/tau,
optionally tilted per chunk by the model's own predictive entropy:

    q(v|h)  = p(v|h)^alpha / sum_v p(v|h)^alpha        (the tau sampler)
    log rho = sum_t log sum_v p(v|h_t)^alpha - lambda * sum_c Hbar(y_c)

`scripts/exp64_targets.py` proves and verifies that ptilde = q rho and that
0 < rho <= 1 for alpha >= 1, lambda >= 0, so the paper's ergodicity and rate
results carry over unchanged.  Note the tilt divides by the REALISED chunk
length, so rho accrues per CHUNK, not per token; that is exactly the
granularity SMC and RE need, and MH needs only the whole-sequence value.

Kept separate from `harness/online.py` so the multi-reward path is untouched.
"""
import time

import numpy as np
import torch


class PoweredGen:
    """Batched chunked generation from q ∝ p^alpha, tracking the powered
    normaliser and the predictive entropy per token."""

    def __init__(self, model, tokenizer, prompts, max_new_tokens, alpha,
                 lam=0.0, eos_id=None, device=None, max_batch=32,
                 stop_ids=(), allowed=None):
        self.m, self.tok = model, tokenizer
        self.prompts = [list(p) for p in prompts]
        self.T = int(max_new_tokens)
        self.alpha, self.lam = float(alpha), float(lam)
        self.eos_id = tokenizer.eos_token_id if eos_id is None else eos_id
        self.stop_ids = set(stop_ids) | {self.eos_id}
        self.device = device or next(model.parameters()).device
        self.max_batch = max_batch
        # an optional vocabulary restriction, used only to make the problem
        # enumerable for validation; states then carry POSITIONS in the
        # allowed set and are mapped back to token ids before any forward pass
        self.allowed = None if allowed is None else np.asarray(allowed)
        self.tok_evals = 0
        self.fwd_tokens = 0

    def _scores(self, logits):
        """alpha * log p, its log-normaliser, and the predictive entropy."""
        if self.allowed is not None:
            logits = logits[:, torch.as_tensor(self.allowed,
                                               device=logits.device)]
        lp = torch.log_softmax(logits.float(), dim=-1)
        sc = self.alpha * lp
        lz = torch.logsumexp(sc, dim=-1)             # log sum_v p^alpha
        H = -(torch.exp(lp) * lp).sum(dim=-1)        # predictive entropy
        return sc, lz, H

    @torch.no_grad()
    def _prefill(self, prefixes, pidx):
        pad = self.tok.pad_token_id
        if pad is None:
            pad = self.eos_id
        def _ids(pp):
            return ([int(self.allowed[t]) for t in pp]
                    if self.allowed is not None else list(pp))
        seqs = [self.prompts[pi] + _ids(p) for pi, p in zip(pidx, prefixes)]
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), pad, dtype=torch.long,
                         device=self.device)
        att = torch.zeros((len(seqs), n), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):                      # LEFT padding
            ids[i, n - len(s):] = torch.tensor(s, device=self.device)
            att[i, n - len(s):] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        self.fwd_tokens += int(att.sum().item())
        # Only the last position's logits are ever used.  Without this the
        # prefill materialises a (batch x length x vocab) logit tensor -- at
        # 3072 tokens and a 152k vocabulary that is tens of gigabytes and
        # OOMs immediately.
        out = self.m(input_ids=ids, attention_mask=att, position_ids=pos,
                     use_cache=True, logits_to_keep=1)
        sc, lz, H = self._scores(out.logits[:, -1, :])
        return sc, lz, H, out.past_key_values, att

    @torch.no_grad()
    def _advance(self, tok, past, att):
        att = torch.cat([att, torch.ones((att.shape[0], 1), dtype=torch.long,
                                         device=self.device)], dim=1)
        pos = (att.cumsum(-1) - 1).clamp(min=0)[:, -1:]
        self.fwd_tokens += int(tok.shape[0])
        out = self.m(input_ids=tok[:, None], attention_mask=att,
                     position_ids=pos, past_key_values=past, use_cache=True,
                     logits_to_keep=1)
        sc, lz, H = self._scores(out.logits[:, -1, :])
        return sc, lz, H, out.past_key_values, att

    @torch.no_grad()
    def extend(self, prefixes, limits, rng, pidx=None):
        """Extend each prefix by at most limits[i] tokens, stopping at a stop
        token or the cap.  Returns per state (tokens, log z, log q, entropy,
        terminated)."""
        if len(prefixes) > self.max_batch:
            a, b, c, d, e = [], [], [], [], []
            for i in range(0, len(prefixes), self.max_batch):
                j = slice(i, i + self.max_batch)
                r = self._extend(prefixes[j], limits[j], rng,
                                 None if pidx is None else pidx[j])
                a += r[0]; b += r[1]; c += r[2]; d += r[3]; e.append(r[4])
            return a, b, c, d, np.concatenate(e)
        return self._extend(prefixes, limits, rng, pidx)

    @torch.no_grad()
    def _extend(self, prefixes, limits, rng, pidx=None):
        """Rows that cannot generate anything are dropped BEFORE the prefill.

        In He's ladder most replicas hold already-terminated sequences -- a
        math solution occupies three or four of sixteen levels -- so without
        this the majority of edges pay a full prefill of a long prefix to
        produce no tokens at all."""
        B = len(prefixes)
        pidx = [0] * B if pidx is None else pidx
        keep = [i for i in range(B)
                if limits[i] > 0 and len(prefixes[i]) < self.T]
        if len(keep) < B:
            if not keep:
                return ([[] for _ in range(B)], [[] for _ in range(B)],
                        [[] for _ in range(B)], [[] for _ in range(B)],
                        np.zeros(B, dtype=bool))
            r = self._extend_live([prefixes[i] for i in keep],
                                  [limits[i] for i in keep], rng,
                                  [pidx[i] for i in keep])
            ot = [[] for _ in range(B)]
            ol = [[] for _ in range(B)]
            og = [[] for _ in range(B)]
            oh = [[] for _ in range(B)]
            tm = np.zeros(B, dtype=bool)
            for j, i in enumerate(keep):
                ot[i], ol[i], og[i], oh[i] = r[0][j], r[1][j], r[2][j], r[3][j]
                tm[i] = r[4][j]
            return ot, ol, og, oh, tm
        return self._extend_live(prefixes, limits, rng, pidx)

    @torch.no_grad()
    def _extend_live(self, prefixes, limits, rng, pidx):
        B = len(prefixes)
        sc, lz, H, past, att = self._prefill(prefixes, pidx)
        ot = [[] for _ in range(B)]
        ol = [[] for _ in range(B)]
        og = [[] for _ in range(B)]
        oh = [[] for _ in range(B)]
        term = np.zeros(B, dtype=bool)
        cur = np.array([len(p) for p in prefixes])
        live = np.array([limits[i] > 0 and cur[i] < self.T for i in range(B)])
        for _ in range(int(max(limits)) if B else 0):
            if not live.any():
                break
            lq = (sc - lz[:, None])
            p = torch.exp(lq).double().cpu().numpy()
            p = p / p.sum(axis=1, keepdims=True)
            u = rng.random((B, 1))
            k = (np.cumsum(p, axis=1) < u).sum(axis=1).clip(0, p.shape[1] - 1)
            lzn = lz.double().cpu().numpy()
            lqn = lq.double().cpu().numpy()
            hn = H.double().cpu().numpy()
            for i in range(B):
                if not live[i]:
                    continue
                ot[i].append(int(k[i]))
                ol[i].append(float(lzn[i]))
                og[i].append(float(lqn[i, k[i]]))
                oh[i].append(float(hn[i]))
                cur[i] += 1
                self.tok_evals += 1
                real = (int(self.allowed[k[i]]) if self.allowed is not None
                        else int(k[i]))
                if real in self.stop_ids:
                    term[i] = True
                    live[i] = False
                elif cur[i] >= self.T or len(ot[i]) >= limits[i]:
                    live[i] = False
            if not live.any():
                break
            feed = torch.as_tensor(
                [int(self.allowed[k[i]]) if self.allowed is not None
                 else int(k[i]) for i in range(B)], device=self.device)
            sc, lz, H, past, att = self._advance(feed, past, att)
        return ot, ol, og, oh, term


# --------------------------------------------------------------------------
# a state is (tokens, log z, log q, entropy, terminated); rho accrues per CHUNK
# --------------------------------------------------------------------------
def _done(gen, st):
    return bool(st[4]) or len(st[0]) >= gen.T


def chunk_lrho(gen, lz, H):
    """The chunk's contribution to log rho: the powered normalisers minus the
    entropy tilt, which divides by the REALISED chunk length."""
    if not lz:
        return 0.0
    return float(np.sum(lz)) - gen.lam * float(np.mean(H))


def _empty():
    return ([], [], [], [], False)


def draw_q(gen, pidx, B, rng):
    """One complete draw per entry, chunk by chunk, accumulating log rho at
    chunk granularity."""
    st = [_empty() for _ in pidx]
    lr = np.zeros(len(pidx))
    while True:
        live = [i for i, s in enumerate(st) if not _done(gen, s)]
        if not live:
            break
        pref = [st[i][0] for i in live]
        lim = [min(B, gen.T - len(p)) for p in pref]
        tk, lz, lq, hh, tm = gen.extend(pref, lim, rng,
                                        pidx=[pidx[i] for i in live])
        for j, i in enumerate(live):
            t, l, g, h, _ = st[i]
            st[i] = (t + tk[j], l + lz[j], g + lq[j], h + hh[j],
                     bool(tm[j]))
            lr[i] += chunk_lrho(gen, lz[j], hh[j])
    return st, lr


def mh(gen, pidx, k, B, rng, trace=False):
    cur, lrc = draw_q(gen, pidx, B, rng)
    tr = [[cur[i]] for i in range(len(pidx))] if trace else None
    acc = np.zeros(len(pidx))
    for it in range(k):
        pr, lrp = draw_q(gen, pidx, B, rng)
        u = np.log(rng.random(len(pidx)))
        for i in range(len(pidx)):
            if u[i] <= lrp[i] - lrc[i]:
                cur[i], lrc[i] = pr[i], lrp[i]
                acc[i] += 1
        if trace:
            for i in range(len(pidx)):
                tr[i].append(cur[i])
    d = {"acceptance": acc / max(k, 1)}
    return (cur, d, tr) if trace else (cur, d)


def sir(gen, pidx, N, B, rng, trace=False):
    flat = [p for p in pidx for _ in range(N)]
    st, lr = draw_q(gen, flat, B, rng)
    out, ess, pop = [], [], []
    for i in range(len(pidx)):
        l = lr[i * N:(i + 1) * N]
        w = np.exp(l - l.max()); w /= w.sum()
        j = int(np.searchsorted(np.cumsum(w), rng.random()))
        out.append(st[i * N + min(j, N - 1)])
        ess.append(float(1.0 / np.sum(w * w)))
        pop.append(st[i * N:(i + 1) * N])
    d = {"ess": np.array(ess)}
    return (out, d, pop) if trace else (out, d)


def smc(gen, pidx, P, B, rng, adaptive=False, trace=False):
    """He Algorithm 1 with the chunk weight G = the chunk's log rho."""
    E = len(pidx)
    st = [[_empty() for _ in range(P)] for _ in range(E)]
    lw = np.zeros((E, P))
    n_re = np.zeros(E)
    while True:
        req, who = [], []
        for e in range(E):
            for p in range(P):
                if not _done(gen, st[e][p]):
                    req.append(st[e][p][0]); who.append((e, p))
        if not req:
            break
        lim = [min(B, gen.T - len(r)) for r in req]
        tk, lz, lq, hh, tm = gen.extend(req, lim, rng,
                                        pidx=[pidx[e] for e, _ in who])
        for j, (e, p) in enumerate(who):
            t, l, g, h, _ = st[e][p]
            st[e][p] = (t + tk[j], l + lz[j], g + lq[j], h + hh[j],
                        bool(tm[j]))
            lw[e, p] += chunk_lrho(gen, lz[j], hh[j])
        if all(_done(gen, st[e][p]) for e in range(E) for p in range(P)):
            break
        for e in range(E):
            w = np.exp(lw[e] - lw[e].max()); w /= w.sum()
            if (not adaptive) or (1.0 / np.sum(w * w)) < 0.5 * P:
                idx = np.searchsorted(np.cumsum(w), rng.random(P)).clip(0, P - 1)
                st[e] = [tuple(st[e][i]) for i in idx]
                lw[e] = 0.0
                n_re[e] += 1
    out, ess, pop = [], [], []
    for e in range(E):
        w = np.exp(lw[e] - lw[e].max()); w /= w.sum()
        j = int(np.searchsorted(np.cumsum(w), rng.random()))
        out.append(st[e][min(j, P - 1)])
        ess.append(float(1.0 / np.sum(w * w)))
        pop.append(list(st[e]))
    d = {"ess": np.array(ess), "resamples": n_re}
    return (out, d, pop) if trace else (out, d)


def re(gen, pidx, B, iters, rng, init="coupled", trace=False):
    """He Algorithm 2 on the powered/tilted target.  The exchange ratio is the
    same telescoped object: the chunk's log rho for the extension minus the
    chunk's log rho for the piece removed from the longer replica."""
    E = len(pidx)
    M = max(1, gen.T // B)
    lens = [i * B for i in range(M)] + [gen.T]
    rep = [[None] * (M + 1) for _ in range(E)]
    full, _ = draw_q(gen, pidx, B, rng)
    for e in range(E):
        f = full[e]
        for mi, n in enumerate(lens):
            rep[e][mi] = ((list(f[0]), list(f[1]), list(f[2]), list(f[3]),
                           f[4]) if len(f[0]) <= n else
                          (list(f[0][:n]), list(f[1][:n]), list(f[2][:n]),
                           list(f[3][:n]), False))
    tr = [[rep[e][-1]] for e in range(E)] if trace else None
    acc = np.zeros(E); tot = np.zeros(E)
    for s in range(1, iters + 1):
        edges = [m for m in range(1, M + 1) if m % 2 == s % 2]
        if not edges:
            continue
        req, lim, who = [], [], []
        for e in range(E):
            for m in edges:
                x = rep[e][m - 1]
                req.append(list(x[0]))
                lim.append(0 if _done(gen, x) else lens[m] - lens[m - 1])
                who.append((e, m))
        tk, lz, lq, hh, tm = gen.extend(req, lim, rng,
                                        pidx=[pidx[e] for e, _ in who])
        u = np.log(rng.random(len(who)))
        for j, (e, m) in enumerate(who):
            x, y = rep[e][m - 1], rep[e][m]
            n = lens[m - 1]
            if len(y[0]) <= n:
                ym, lG_d = y, 0.0
            else:
                ym = (list(y[0][:n]), list(y[1][:n]), list(y[2][:n]),
                      list(y[3][:n]), False)
                lG_d = chunk_lrho(gen, list(y[1][n:]), list(y[3][n:]))
            lG_c = chunk_lrho(gen, lz[j], hh[j])
            tot[e] += 1
            if u[j] <= lG_c - lG_d:
                acc[e] += 1
                rep[e][m - 1] = ym
                rep[e][m] = (list(x[0]) + tk[j], list(x[1]) + lz[j],
                             list(x[2]) + lq[j], list(x[3]) + hh[j],
                             bool(tm[j]) if lim[j] > 0 else x[4])
        if trace:
            for e in range(E):
                tr[e].append(rep[e][-1])
    d = {"acceptance": acc / np.maximum(tot, 1)}
    out = [rep[e][-1] for e in range(E)]
    return (out, d, tr) if trace else (out, d)
