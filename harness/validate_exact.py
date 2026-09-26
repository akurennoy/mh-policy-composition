"""Day-0 validation: check the LLM harness against exact enumeration.

Restricts generation to K allowed tokens and T steps with two tiny real
models, enumerates all K^T sequences, and verifies:
  1. decode-path (lrho, logq, logptilde) match teacher-forced enumeration;
  2. the proposal q is normalised and the sampler's empirical distribution
     matches it (TV compared against a same-N resampling baseline);
  3. MH n-step empirical marginals match the exact independence-MH kernel;
  4. greedy decode equals stepwise argmax through the enumeration table.
"""
import argparse
import itertools

import numpy as np
import torch

from .mh import chains_for_prompts, diagnostics
from .mod_decode import MODDecoder


def enumerate_exact(dec, prompt_ids, allowed, T):
    K = len(allowed)
    seqs = np.array(list(itertools.product(range(K), repeat=T)))
    S = len(seqs)
    allowed_t = torch.tensor(allowed, dtype=torch.long, device=dec.device)
    L0 = len(prompt_ids)
    inp = torch.tensor(
        [list(prompt_ids) + [allowed[d] for d in row] for row in seqs],
        dtype=torch.long, device=dec.device)
    scores = None
    with torch.no_grad():
        for m, w in zip(dec.models, dec.weights):
            logits = m(input_ids=inp).logits.float()
            lp = torch.log_softmax(logits[:, :, allowed_t], dim=-1)
            scores = w * lp if scores is None else scores + w * lp
    lpt = np.zeros(S)
    lrho = np.zeros(S)
    step_scores = np.zeros((S, T, K))
    for t in range(T):
        step = scores[:, L0 - 1 + t, :]
        step_scores[:, t, :] = step.cpu().numpy()
        logz = torch.logsumexp(step, dim=-1)
        chosen = step.gather(1, torch.tensor(seqs[:, t], device=dec.device)
                             .unsqueeze(1)).squeeze(1)
        lpt += chosen.cpu().numpy()
        lrho += logz.cpu().numpy()
    logq = lpt - lrho
    return seqs, lpt, lrho, logq, step_scores


def seq_index(tokens, allowed, K):
    pos = {a: i for i, a in enumerate(allowed)}
    idx = 0
    for t in tokens:
        idx = idx * K + pos[t]
    return idx


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


def emp(dist_idx, S, N):
    return np.bincount(dist_idx, minlength=S) / N


def exact_mh_marginal(q, lrho, n, mu0):
    A = np.exp(np.minimum(0.0, lrho[None, :] - lrho[:, None]))
    Kmat = q[None, :] * A
    rs = Kmat.sum(axis=1)
    Kmat[np.diag_indices(len(q))] += 1.0 - rs
    mu = mu0.copy()
    for _ in range(n):
        mu = Kmat.T @ mu
    return mu


def baseline_tv(p, N, rng, reps=20):
    p = np.asarray(p) / np.sum(p)
    vals = [tv(emp(rng.choice(len(p), size=N, p=p), len(p), N), p)
            for _ in range(reps)]
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["EleutherAI/pythia-160m", "EleutherAI/pythia-410m"])
    ap.add_argument("--weights", nargs="+", type=float, default=[0.6, 0.4])
    ap.add_argument("--prompt", default="The")
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--n-q", type=int, default=20000)
    ap.add_argument("--n-chains", type=int, default=8000)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None,
                    help="torch dtype name, e.g. float32 (default: decoder's choice)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.models[0])
    words = [" the", " a", " and", " of", " to"]
    allowed = []
    for wd in words:
        ids = tok(wd).input_ids
        assert len(ids) == 1, wd
        allowed.append(ids[0])
    allowed = sorted(allowed)
    K = len(allowed)
    S = K ** args.T
    prompt_ids = tok(args.prompt).input_ids
    print(f"models={args.models} K={K} T={args.T} S={S} device query...")

    dec = MODDecoder(args.models, args.weights, device=args.device,
                     dtype=getattr(torch, args.dtype) if args.dtype else None,
                     allowed_token_ids=allowed)
    print(f"device={dec.device}")
    rng = np.random.default_rng(args.seed)

    seqs, lpt, lrho, logq, step_scores = enumerate_exact(
        dec, prompt_ids, allowed, args.T)
    q = np.exp(logq)
    pstar = np.exp(lpt - torch.logsumexp(torch.tensor(lpt), 0).item())
    ok_norm = abs(q.sum() - 1.0) < 1e-4
    print(f"[{'PASS' if ok_norm else 'FAIL'}] q normalised: sum={q.sum():.6f}")

    def sample_rollouts(n_total):
        toks, lr, lq, lp = [], [], [], []
        done = 0
        while done < n_total:
            b = min(args.batch, n_total - done)
            out = dec.generate(prompt_ids, b, args.T, rng=rng)
            toks += out["tokens"]; lr += out["lrho"]
            lq += out["logq"]; lp += out["logptilde"]
            done += b
        idx = np.array([seq_index(t, allowed, K) for t in toks])
        return idx, np.array(lr), np.array(lq), np.array(lp)

    idx, lr, lq, lp = sample_rollouts(args.n_q)
    err = max(np.abs(lr - lrho[idx]).max(), np.abs(lq - logq[idx]).max(),
              np.abs(lp - lpt[idx]).max())
    ok_consist = err < 2e-3
    print(f"[{'PASS' if ok_consist else 'FAIL'}] decode vs enumeration: "
          f"max |diff| = {err:.2e}")

    t_obs = tv(emp(idx, S, args.n_q), q)
    t_base, t_sd = baseline_tv(q, args.n_q, rng)
    ok_q = t_obs < t_base + 5 * t_sd + 0.01
    print(f"[{'PASS' if ok_q else 'FAIL'}] sampler matches q: "
          f"TV={t_obs:.4f} vs baseline {t_base:.4f}±{t_sd:.4f}")

    g = dec.generate(prompt_ids, 1, args.T, greedy=True)
    cur = []
    for t in range(args.T):
        ref = 0
        for i, d in enumerate(cur):
            ref += d * K ** (args.T - 1 - i)
        cur.append(int(np.argmax(step_scores[ref, t, :])))
    greedy_exact = [allowed[d] for d in cur]
    ok_greedy = g["tokens"][0] == greedy_exact
    print(f"[{'PASS' if ok_greedy else 'FAIL'}] greedy decode matches "
          f"stepwise argmax: {g['tokens'][0]} vs {greedy_exact}")

    R = args.n_max + 1
    idx_c, lr_c, _, _ = sample_rollouts(args.n_chains * R)
    idx_c = idx_c.reshape(args.n_chains, R)
    lr_c = lr_c.reshape(args.n_chains, R)
    states, accepts = chains_for_prompts(lr_c, seed=args.seed + 1)
    print("diagnostics:", {k: (np.round(v, 3).tolist()
                               if isinstance(v, np.ndarray) else
                               v if not isinstance(v, list) else
                               [round(x, 3) for x in v])
                           for k, v in
                           diagnostics(lr_c, states, accepts).items()})
    all_ok = ok_norm and ok_consist and ok_q and ok_greedy
    for n in [1, args.n_max // 2, args.n_max]:
        chain_idx = np.take_along_axis(idx_c, states[:, n - 1:n], axis=1)[:, 0]
        mu_n = exact_mh_marginal(q, lrho, n, q)
        t_obs = tv(emp(chain_idx, S, args.n_chains), mu_n)
        t_base, t_sd = baseline_tv(mu_n, args.n_chains, rng)
        ok = t_obs < t_base + 5 * t_sd + 0.01
        all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] MH marginal n={n}: "
              f"TV={t_obs:.4f} vs baseline {t_base:.4f}±{t_sd:.4f}")
    kl0 = np.sum(emp(idx, S, args.n_q) *
                 np.where(emp(idx, S, args.n_q) > 0,
                          np.log(np.maximum(emp(idx, S, args.n_q), 1e-300))
                          - np.log(pstar), 0))
    print(f"info: KL(q_emp||p*)={kl0:.4f}, "
          f"TV(q,p*)={tv(q, pstar):.4f} (bias being corrected)")
    print("ALL CHECKS PASS" if all_ok else "SOME CHECKS FAILED")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
