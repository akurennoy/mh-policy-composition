import csv
import os
import numpy as np

KS = [0, 1, 2, 3, 5, 8, 12, 20, 32, 50]

CONFIGS = [
    dict(name="base",  M=3, V=4, T=6,  alpha=0.5, R=20, N=200_000, mc=True),
    dict(name="peaky", M=3, V=4, T=6,  alpha=0.2, R=20, N=200_000, mc=True),
    dict(name="flat",  M=3, V=4, T=6,  alpha=1.0, R=20, N=200_000, mc=True),
    dict(name="short", M=3, V=4, T=3,  alpha=0.5, R=20, N=200_000, mc=True),
    dict(name="long",  M=3, V=4, T=10, alpha=0.5, R=10, N=200_000, mc=False),
]


def build(cfg, rng, w_fixed=None):
    """Enumerate the toy problem. `w_fixed` overrides the random weight AFTER
    it is drawn, so the policies are bit-identical to the default path (the
    rng stream is untouched) -- that is what lets the equal-weight frontier
    figure reuse Figure 4's policies exactly."""
    V, T, M, alpha = cfg["V"], cfg["T"], cfg["M"], cfg["alpha"]
    offsets = [(V**l - 1) // (V - 1) for l in range(T + 1)]
    P = offsets[T]
    probs = rng.dirichlet(np.full(V, alpha), size=(M, P))
    logpi = np.log(np.clip(probs, 1e-300, None))
    w = rng.dirichlet(np.ones(M))
    if w_fixed is not None:
        w = np.asarray(w_fixed, dtype=np.float64)
    logg = np.tensordot(w, logpi, axes=(0, 0))
    logzloc = np.logaddexp.reduce(logg, axis=1)
    logqloc = logg - logzloc[:, None]

    S = V**T
    idx = np.arange(S, dtype=np.int64)
    logptilde = np.zeros(S)
    lrho = np.zeros(S)
    logq = np.zeros(S)
    for t in range(1, T + 1):
        node = offsets[t - 1] + idx // V ** (T - t + 1)
        dig = (idx // V ** (T - t)) % V
        logptilde += logg[node, dig]
        lrho += logzloc[node]
        logq += logqloc[node, dig]
    assert np.allclose(logptilde - lrho, logq, atol=1e-9)
    lZ = np.logaddexp.reduce(logptilde)
    logpstar = logptilde - lZ
    q = np.exp(logq)
    assert abs(q.sum() - 1.0) < 1e-8
    assert np.allclose(np.logaddexp.reduce(logq + lrho), lZ, atol=1e-8)

    node, rank = 0, 0
    for t in range(T):
        d = int(np.argmax(logqloc[node]))
        rank = rank * V + d
        if t + 1 < T:
            node = offsets[t + 1] + rank
    greedy_idx = rank

    return dict(S=S, q=q, lrho=lrho, logpstar=logpstar, lZ=float(lZ),
                greedy_idx=greedy_idx, logptilde=logptilde, logq=logq, w=w,
                V=V, T=T)


def kl_fwd(mu, logpstar):
    m = mu > 0
    return float(np.sum(mu[m] * (np.log(mu[m]) - logpstar[m])))


def kl_rev(mu, logpstar):
    pstar = np.exp(logpstar)
    if np.any((mu <= 0) & (pstar > 0)):
        return float("inf")
    m = pstar > 0
    return float(np.sum(pstar[m] * (logpstar[m] - np.log(mu[m]))))


def mh_step_sorted(mu, qs, lr, rej):
    with np.errstate(divide="ignore"):
        lm = np.log(mu)
    c1 = np.cumsum(mu)
    suff = np.logaddexp.accumulate((lm - lr)[::-1])[::-1]
    suff_excl = np.concatenate((suff[1:], [-np.inf]))
    accept_mass = c1 + np.exp(lr + suff_excl)
    new = qs * accept_mass + mu * rej
    s = new.sum()
    assert abs(s - 1.0) < 1e-6
    return new / s


def sorted_kernel_parts(prob):
    order = np.argsort(prob["lrho"])
    lr = prob["lrho"][order]
    qs = prob["q"][order]
    with np.errstate(divide="ignore"):
        lqs = np.log(qs)
    cq_excl = np.concatenate(([0.0], np.cumsum(qs)[:-1]))
    pre = np.logaddexp.accumulate(lqs + lr)
    pre_excl = np.concatenate(([-np.inf], pre[:-1]))
    rej = np.clip(cq_excl - np.exp(pre_excl - lr), 0.0, 1.0)
    return order, lr, qs, rej


def exact_kls(prob, ks, init, parts):
    order, lr, qs, rej = parts
    lps = prob["logpstar"][order]
    if init == "sample":
        mu = qs.copy()
    else:
        mu = np.zeros(prob["S"])
        inv = np.empty(prob["S"], dtype=np.int64)
        inv[order] = np.arange(prob["S"])
        mu[inv[prob["greedy_idx"]]] = 1.0
    out = {}
    if 0 in ks:
        out[0] = (kl_fwd(mu, lps), kl_rev(mu, lps))
    for k in range(1, max(ks) + 1):
        mu = mh_step_sorted(mu, qs, lr, rej)
        if k in ks:
            out[k] = (kl_fwd(mu, lps), kl_rev(mu, lps))
    return out


def mc_kls(prob, ks, N, rng, init):
    cum = np.cumsum(prob["q"])
    lrho = prob["lrho"]
    S = prob["S"]

    def draw(n):
        return np.minimum(np.searchsorted(cum, rng.random(n)), S - 1)

    def kl_emp(y):
        counts = np.bincount(y, minlength=S)
        nz = counts > 0
        ph = counts[nz] / N
        return float(np.sum(ph * (np.log(ph) - prob["logpstar"][nz])))

    y = draw(N) if init == "sample" else np.full(N, prob["greedy_idx"], dtype=np.int64)
    out = {}
    acc_sum = 0.0
    if 0 in ks:
        out[0] = (kl_emp(y), float("nan"))
    for k in range(1, max(ks) + 1):
        yp = draw(N)
        acc = np.log(rng.random(N)) <= lrho[yp] - lrho[y]
        y = np.where(acc, yp, y)
        acc_sum += float(acc.mean())
        if k in ks:
            out[k] = (kl_emp(y), acc_sum / k)
    return out


def dense_check():
    rng = np.random.default_rng(7)
    prob = build(dict(V=3, T=3, M=2, alpha=0.7), rng)
    S, q, lrho = prob["S"], prob["q"], prob["lrho"]
    A = np.exp(np.minimum(0.0, lrho[None, :] - lrho[:, None]))
    K = q[None, :] * A
    rs = K.sum(axis=1)
    K[np.diag_indices(S)] += 1.0 - rs
    parts = sorted_kernel_parts(prob)
    order, lr, qs, rej = parts
    mu_dense = q.copy()
    mu_sorted = qs.copy()
    for _ in range(5):
        mu_dense = K.T @ mu_dense
        mu_sorted = mh_step_sorted(mu_sorted, qs, lr, rej)
        assert np.allclose(mu_dense[order], mu_sorted, atol=1e-12)
    ps = np.exp(prob["logpstar"])
    assert np.allclose(K.T @ ps, ps, atol=1e-12)
    ps_sorted = ps[order]
    assert np.allclose(mh_step_sorted(ps_sorted, qs, lr, rej), ps_sorted, atol=1e-12)
    print("dense kernel cross-check: OK")


def main():
    dense_check()
    rows = []
    for ci, cfg in enumerate(CONFIGS):
        for rep in range(cfg["R"]):
            rng = np.random.default_rng([20260720, ci, rep])
            prob = build(cfg, rng)
            parts = sorted_kernel_parts(prob)
            order, lr, qs, rej = parts
            ps_sorted = np.exp(prob["logpstar"][order])
            drift = np.abs(mh_step_sorted(ps_sorted, qs, lr, rej) - ps_sorted).max()
            assert drift < 1e-9, drift
            Z = float(np.exp(prob["lZ"]))
            rho_max = float(np.exp(prob["lrho"].max()))
            for init in ["sample", "greedy"]:
                ek = exact_kls(prob, KS, init, parts)
                mk = mc_kls(prob, KS, cfg["N"], rng, init) if cfg["mc"] else None
                for k in KS:
                    rows.append(dict(
                        config=cfg["name"], rep=rep, init=init, k=k,
                        kl_exact=ek[k][0], kl_rev_exact=ek[k][1],
                        kl_mc=mk[k][0] if mk else float("nan"),
                        acc_mc=mk[k][1] if mk else float("nan"),
                        Z=Z, rho_max=rho_max))
            print(f"{cfg['name']} rep {rep + 1}/{cfg['R']} done")

    os.makedirs("results", exist_ok=True)
    with open("results/results.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)

    print("\n=== mean KL(sampler || p*) over replications ===")
    print(f"{'config':<7}{'init':<8}{'k':>4}{'KL exact':>12}{'KL MC':>12}"
          f"{'+-se(MC)':>10}{'acc':>7}")
    for cfg in CONFIGS:
        for init in ["sample", "greedy"]:
            for k in KS:
                sel = [r for r in rows
                       if r["config"] == cfg["name"] and r["init"] == init
                       and r["k"] == k]
                ex = np.array([r["kl_exact"] for r in sel])
                mc = np.array([r["kl_mc"] for r in sel])
                ac = np.array([r["acc_mc"] for r in sel])
                se = (np.nanstd(mc, ddof=1) / np.sqrt(len(mc))
                      if cfg["mc"] else float("nan"))
                print(f"{cfg['name']:<7}{init:<8}{k:>4}{ex.mean():>12.5f}"
                      f"{np.nanmean(mc):>12.5f}{se:>10.5f}"
                      f"{np.nanmean(ac):>7.3f}")
        sel0 = [r for r in rows if r["config"] == cfg["name"]
                and r["init"] == "sample" and r["k"] == 0]
        z = np.array([r["Z"] for r in sel0])
        rm = np.array([r["rho_max"] for r in sel0])
        rate = 1.0 - z / rm
        print(f"{cfg['name']}: mean Z={z.mean():.4f}  mean rho_max={rm.mean():.4f}"
              f"  mean geo-bound rate (1 - Z/rho_max)={rate.mean():.4f}")


if __name__ == "__main__":
    main()
