"""Online chunk-level decoding for He et al.'s Algorithms 1 and 2.

The paper's other baselines can all be reconstructed offline from a recorded
pool of finished rollouts.  SMC and replica exchange cannot: SMC resamples at
intermediate PREFIXES, and He-style RE holds replicas at different prefix
LENGTHS and truncates them.  Both therefore need a decoder that can

  * extend a given prefix by a chunk of at most B tokens, stopping at EOS,
    accumulating log z(h_t) per token from the same locally normalised
    product q the paper corrects, and
  * truncate a state back to a shorter prefix at NO model cost, because those
    conditionals were already evaluated when the state was built.

That is what this module provides.  Prefix conditionals are recomputed by a
batched prefill rather than by carrying and cropping per-replica KV caches:
truncation is then free and exact, at the price of redundant compute that is
visible in wall clock but not in the algorithmic token count.  Both are
reported, and the token count is the budget metric, matching how He et al.
count.

Every method returns ONE terminal draw per run, pre-specified per method:
the resampled terminal SMC particle, the final-level RE replica, the MH
endpoint, or the SIR draw.  A population is never compared against a single
chain state.
"""
import numpy as np
import torch


class ChunkGen:
    """Batched chunked generation from the product proposal q, for one prompt.

    `logz` is accumulated per generated token, so the correction factor of a
    state is the sum over its tokens and any prefix of it is a prefix sum --
    which is what makes truncation free.
    """

    def __init__(self, dec, prompt_ids, max_new_tokens, eos_id=None,
                 allowed=None):
        """`prompt_ids` is one prompt, or a list of prompts; states then carry
        a prompt index so that independent chains on DIFFERENT prompts share
        one batched forward pass."""
        self.dec = dec
        if len(prompt_ids) and isinstance(prompt_ids[0], (list, tuple)):
            self.prompts = [list(p) for p in prompt_ids]
        else:
            self.prompts = [list(prompt_ids)]
        self.prompt = self.prompts[0]
        self.T = int(max_new_tokens)
        self.allowed = allowed          # np array of token ids, or None
        if allowed is not None:
            self.eos_pos = int(np.where(np.asarray(allowed) == eos_id)[0][0])
        else:
            self.eos_pos = None
        self.eos_id = dec.eos_id if eos_id is None else eos_id
        self.max_batch = 256            # cap on sequences per forward pass
        self.tok_evals = 0              # algorithmic model-token evaluations
        self.fwd_tokens = 0             # tokens actually forwarded (with the
                                        # prefill redundancy of this harness)

    @torch.no_grad()
    def _prefill(self, prefixes, pidx=None):
        """One batched forward pass over prompt+prefix for each state."""
        dev = self.dec.device
        pidx = [0] * len(prefixes) if pidx is None else pidx
        # states store POSITIONS in the allowed set; the model needs real ids
        def _ids(p):
            return ([int(self.allowed[t]) for t in p]
                    if self.allowed is not None else list(p))
        seqs = [self.prompts[pi] + _ids(p) for pi, p in zip(pidx, prefixes)]
        n = max(len(s) for s in seqs)
        pad = self.dec.tokenizer.pad_token_id
        if pad is None:
            pad = self.eos_id
        ids = torch.full((len(seqs), n), pad, dtype=torch.long, device=dev)
        att = torch.zeros((len(seqs), n), dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):                    # LEFT padding
            ids[i, n - len(s):] = torch.tensor(s, device=dev)
            att[i, n - len(s):] = 1
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        self.fwd_tokens += int(att.sum().item())
        scores, pasts = None, []
        for m, w in zip(self.dec.models, self.dec.weights):
            out = m(input_ids=ids, attention_mask=att, position_ids=pos,
                    use_cache=True)
            lg = out.logits[:, -1, :self.dec.common_vocab].float()
            if self.allowed is not None:
                lg = lg[:, torch.as_tensor(self.allowed, device=dev)]
            lp = torch.log_softmax(lg, dim=-1)
            scores = w * lp if scores is None else scores + w * lp
            pasts.append(out.past_key_values)
        return scores, pasts, att

    @torch.no_grad()
    def _advance(self, tok, pasts, att):
        dev = self.dec.device
        att = torch.cat([att, torch.ones((att.shape[0], 1), dtype=torch.long,
                                         device=dev)], dim=1)
        pos = (att.cumsum(-1) - 1).clamp(min=0)[:, -1:]
        self.fwd_tokens += int(tok.shape[0])
        scores, new = None, []
        for m, w, past in zip(self.dec.models, self.dec.weights, pasts):
            out = m(input_ids=tok[:, None], attention_mask=att,
                    position_ids=pos, past_key_values=past, use_cache=True)
            lg = out.logits[:, -1, :self.dec.common_vocab].float()
            if self.allowed is not None:
                lg = lg[:, torch.as_tensor(self.allowed, device=dev)]
            lp = torch.log_softmax(lg, dim=-1)
            scores = w * lp if scores is None else scores + w * lp
            new.append(out.past_key_values)
        return scores, new, att

    @torch.no_grad()
    def extend(self, prefixes, limits, rng, pidx=None):
        if len(prefixes) > self.max_batch:
            ot, ol, og, tm = [], [], [], []
            for i in range(0, len(prefixes), self.max_batch):
                j = slice(i, i + self.max_batch)
                a, b, c, d = self._extend(
                    prefixes[j], limits[j], rng,
                    None if pidx is None else pidx[j])
                ot += a; ol += b; og += c; tm.append(d)
            return ot, ol, og, np.concatenate(tm)
        return self._extend(prefixes, limits, rng, pidx)

    @torch.no_grad()
    def _extend(self, prefixes, limits, rng, pidx=None):
        """Extend each prefix by at most limits[i] tokens, stopping at EOS or
        the cap.  Returns per state (new_tokens, per_token_logz, terminated).

        Charges one model-token evaluation per generated token per component
        policy set -- i.e. one per token, since the policies are run in
        lockstep on the same token.
        """
        B = len(prefixes)
        scores, pasts, att = self._prefill(prefixes, pidx)
        out_tok = [[] for _ in range(B)]
        out_lz = [[] for _ in range(B)]
        out_lq = [[] for _ in range(B)]
        term = np.zeros(B, dtype=bool)
        cur = np.array([len(p) for p in prefixes])
        live = np.array([limits[i] > 0 and cur[i] < self.T
                         for i in range(B)])
        for step in range(int(max(limits)) if B else 0):
            if not live.any():
                break
            logz = torch.logsumexp(scores, dim=-1)
            logq = scores - logz[:, None]
            p = torch.exp(logq).double().cpu().numpy()
            p = p / p.sum(axis=1, keepdims=True)
            u = rng.random((B, 1))
            k = (np.cumsum(p, axis=1) < u).sum(axis=1).clip(
                0, p.shape[1] - 1)
            lz = logz.double().cpu().numpy()
            lqn = logq.double().cpu().numpy()
            for i in range(B):
                if not live[i]:
                    continue
                out_tok[i].append(int(k[i]))
                out_lz[i].append(float(lz[i]))
                out_lq[i].append(float(lqn[i, k[i]]))
                cur[i] += 1
                self.tok_evals += 1
                is_eos = (k[i] == self.eos_pos if self.eos_pos is not None
                          else int(k[i]) == self.eos_id)
                if is_eos:
                    term[i] = True
                    live[i] = False
                elif cur[i] >= self.T or len(out_tok[i]) >= limits[i]:
                    live[i] = False
            if not live.any():
                break
            feed = torch.as_tensor(
                [k[i] if self.allowed is None else int(self.allowed[k[i]])
                 for i in range(B)], device=self.dec.device)
            scores, pasts, att = self._advance(feed, pasts, att)
        return out_tok, out_lz, out_lq, term


# --------------------------------------------------------------------------
# a state is (tokens, per-token log z, terminated-by-EOS)
# --------------------------------------------------------------------------
def _done(gen, st):
    """A state stops growing when it has emitted EOS or hit the cap.  The
    EOS flag is element 3: (tokens, log z, log q, terminated)."""
    return bool(st[3]) or len(st[0]) >= gen.T


def _lrho(st):
    return float(np.sum(st[1]))


# ==========================================================================
# batched samplers: many independent chains, on many prompts, per forward pass
# ==========================================================================
def _sum(x):
    return float(np.sum(x)) if len(x) else 0.0


def draw_q_batch(gen, pidx, rng, caps=None):
    """One complete q draw per entry of `pidx`."""
    n = len(pidx)
    caps = [gen.T] * n if caps is None else caps
    tk, lz, lq, tm = gen.extend([[] for _ in range(n)], caps, rng, pidx=pidx)
    return [(tk[i], lz[i], lq[i], bool(tm[i])) for i in range(n)]


def mh_batch(gen, pidx, k, rng):
    """Independence MH for every entry at once: the proposals of all chains
    are drawn in a single batched pass.  The k=0 state is already returnable,
    so `t_first` is the time of the initial draw."""
    import time as _t
    _t0 = _t.time()
    cur = draw_q_batch(gen, pidx, rng)
    t_first = _t.time() - _t0
    acc = np.zeros(len(pidx))
    for _ in range(k):
        pr = draw_q_batch(gen, pidx, rng)
        u = np.log(rng.random(len(pidx)))
        for i in range(len(pidx)):
            if u[i] <= _sum(pr[i][1]) - _sum(cur[i][1]):
                cur[i] = pr[i]
                acc[i] += 1
    return cur, {"acceptance": acc / max(k, 1), "t_first": t_first}


def sir_batch(gen, pidx, N, rng):
    """SIR over N i.i.d. draws per entry."""
    flat = [p for p in pidx for _ in range(N)]
    sts = draw_q_batch(gen, flat, rng)
    out, ess = [], []
    for i in range(len(pidx)):
        blk = sts[i * N:(i + 1) * N]
        lr = np.array([_sum(s[1]) for s in blk])
        w = np.exp(lr - lr.max()); w /= w.sum()
        j = int(np.searchsorted(np.cumsum(w), rng.random()))
        out.append(blk[min(j, N - 1)])
        ess.append(float(1.0 / np.sum(w * w)))
    return out, {"ess": np.array(ess)}


def smc_batch(gen, pidx, P, B, rng, adaptive=False):
    """He Algorithm 1 for every entry at once.  Each entry keeps P particles;
    a particle that emits EOS stops being extended and stays in the pool.
    Returns ONE resampled terminal particle per entry."""
    E = len(pidx)
    st = [[([], [], [], False) for _ in range(P)] for _ in range(E)]
    lw = np.zeros((E, P))
    n_re = np.zeros(E)
    n_chunks = 0
    while True:
        req, who = [], []
        for e in range(E):
            for p in range(P):
                s = st[e][p]
                if not _done(gen, s):
                    req.append(s[0]); who.append((e, p))
        if not req:
            break
        n_chunks += 1
        lim = [min(B, gen.T - len(r)) for r in req]
        tk, lz, lq, tm = gen.extend(req, lim, rng,
                                    pidx=[pidx[e] for e, _ in who])
        for j, (e, p) in enumerate(who):
            t, l, g, _ = st[e][p]
            st[e][p] = (t + tk[j], l + lz[j], g + lq[j], bool(tm[j]))
            lw[e, p] += _sum(lz[j])
        if all(_done(gen, st[e][p]) for e in range(E) for p in range(P)):
            break
        for e in range(E):
            w = np.exp(lw[e] - lw[e].max()); w /= w.sum()
            if (not adaptive) or (1.0 / np.sum(w * w)) < 0.5 * P:
                idx = np.searchsorted(np.cumsum(w), rng.random(P)).clip(0, P - 1)
                st[e] = [tuple(st[e][i]) for i in idx]
                lw[e] = 0.0
                n_re[e] += 1
    out, ess = [], []
    for e in range(E):
        w = np.exp(lw[e] - lw[e].max()); w /= w.sum()
        j = int(np.searchsorted(np.cumsum(w), rng.random()))
        out.append(st[e][min(j, P - 1)])
        ess.append(float(1.0 / np.sum(w * w)))
    return out, {"ess": np.array(ess), "resamples": n_re,
                 "chunks": n_chunks,
                 "mean_len": float(np.mean([len(o[0]) for o in out]))}


def re_batch(gen, pidx, B, N, iters, rng, init="coupled"):
    """He Algorithm 2 for every entry at once.  Within one iteration the
    edges of a parity do not overlap, so all their chunk proposals -- across
    every entry -- go into a single batched forward pass.  Returns the
    final-level replica per entry."""
    import time as _t
    _t0 = _t.time()
    E = len(pidx)
    M = N // B
    lens = [i * B for i in range(M)] + [gen.T]
    rep = [[None] * (M + 1) for _ in range(E)]
    if init == "coupled":
        full = draw_q_batch(gen, pidx, rng)
        for e in range(E):
            f = full[e]
            for mi, n in enumerate(lens):
                if len(f[0]) <= n:
                    rep[e][mi] = (list(f[0]), list(f[1]), list(f[2]), f[3])
                else:
                    rep[e][mi] = (list(f[0][:n]), list(f[1][:n]),
                                  list(f[2][:n]), False)
    else:
        flat = [pidx[e] for e in range(E) for _ in lens]
        caps = [max(n, 1) for _ in range(E) for n in lens]
        d = draw_q_batch(gen, flat, rng, caps=caps)
        for e in range(E):
            for mi, n in enumerate(lens):
                t, l, g, tm = d[e * (M + 1) + mi]
                rep[e][mi] = (([], [], [], False) if n == 0 else
                              (t[:n], l[:n], g[:n], tm and len(t) <= n))
    # the top replica is a complete sequence as soon as it is initialised,
    # so the first returnable sample costs only the initialisation
    t_first = _t.time() - _t0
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
        tk, lz, lq, tm = gen.extend(req, lim, rng,
                                    pidx=[pidx[e] for e, _ in who])
        u = np.log(rng.random(len(who)))
        for j, (e, m) in enumerate(who):
            x, y = rep[e][m - 1], rep[e][m]
            n = lens[m - 1]
            if len(y[0]) <= n:
                ym, lG_d = y, 0.0
            else:
                ym = (list(y[0][:n]), list(y[1][:n]), list(y[2][:n]),
                      False)
                lG_d = _sum(y[1][n:])
            tot[e] += 1
            if u[j] <= _sum(lz[j]) - lG_d:
                acc[e] += 1
                rep[e][m - 1] = ym
                rep[e][m] = (list(x[0]) + tk[j], list(x[1]) + lz[j],
                             list(x[2]) + lq[j],
                             bool(tm[j]) if lim[j] > 0 else x[3])
    return [rep[e][-1] for e in range(E)], {
        "acceptance": acc / np.maximum(tot, 1), "t_first": t_first}
