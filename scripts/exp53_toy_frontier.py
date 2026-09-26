"""EXP53 deliverable #1: the enumerable example in reward-KL space.

Appendix B (Figure `fig:toy`) shows KL(mu_n || p*) falling with the number of
MH steps. That establishes convergence to p* but says nothing about what the
correction buys in the currency the rest of the paper uses -- expected reward
at a given divergence from the reference. This figure puts the same toy
problem on those axes, where, uniquely in this study, EVERY object is exact.

Setting (identical to Appendix B, so the policies are Figure 4's): no prompt,
fixed length T=10 over |V|=4, m=3 autoregressive policies whose per-prefix
conditionals are iid Dirichlet(alpha), one panel per alpha in {0.2, 0.5, 1.0}.
The only change is the weight: equal, w = (1/3, 1/3, 1/3), rather than
Dirichlet-random per replication. `experiment.build(..., w_fixed=)` overrides
w after it is drawn, so the policy draws are bit-identical to Appendix B's.

Reward and reference. The toy has no pi_ref, so take the uniform law over
V^T -- the only y-independent choice, and a valid autoregressive policy. The
reward is then the same implicit reward used at scale,

    r_w(y) = sum_i w_i log( pi_i(y) / pi_ref(y) ) = log ptilde(y) + T log|V|,

and the y-axis is the gain E_p[r_w] - E_pi_ref[r_w], so the frontier leaves
the origin.

Every series is computed by enumeration over the |V|^T = 1,048,576 sequences:

  * the Pareto frontier is the exact tilt p_lam propto pi_ref exp(r_w/lam),
    swept in lam. No importance sampling, so none of the reach limits that
    make the frontier untrustworthy on the LLM tracks (EXP53-RESULTS.md
    section 3) apply here.
  * lam = 1 gives p_lam propto ptilde, i.e. exactly p*, MOD's sequence-level
    target and the MH chain's stationary law. So the chain's target is a
    marked point ON the frontier, and "does the correction move towards the
    frontier" has a yes/no answer with no estimator in the way.
  * q and the chain marginals mu_k are exact too: mu_k is obtained by
    iterating the MH transition kernel on the enumerated state space
    (experiment.mh_step_sorted), so the trajectories carry no Monte Carlo
    error at all.

Two trajectories per panel, k = 0..3, matching Appendix B's two initialisers:
from a q-sample (mu_0 = q) and from the deterministic argmax-MOD sequence
(mu_0 = delta). The second starts at the far right of the KL axis, since a
point mass pays the reference's full surprisal, T log|V| = 13.86 nats.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment import build, mh_step_sorted, sorted_kernel_parts  # noqa:E402


def frontier(logptilde, lams, logref):
    """Exact tilt frontier: p_lam propto pi_ref exp(r_w/lam) with pi_ref
    uniform, so log p_lam = log ptilde / lam up to normalisation.

    Returns (KL(p_lam||pi_ref), E_p_lam[r_w] - E_pi_ref[r_w]) per lam."""
    r_w = logptilde - logref
    base = float(r_w.mean())          # E_pi_ref[r_w]; pi_ref is uniform
    kl, gain = np.empty(len(lams) + 1), np.empty(len(lams) + 1)
    for j, lam in enumerate(lams):
        lp = r_w / lam
        lp -= np.logaddexp.reduce(lp)
        p = np.exp(lp)
        kl[j] = float(p @ (lp - logref))
        gain[j] = float(p @ r_w) - base
    # The exact lam -> 0 endpoint: a point mass on argmax r_w, at divergence
    # -log pi_ref = T log|V| exactly. A finite lam grid only approaches it
    # (lam=0.05 stops at 12.7-13.8 nats), and without the endpoint np.interp
    # CLAMPS when asked for the frontier at 13.863 -- which is precisely where
    # the argmax-initialised chain starts -- understating its k=0 deficit.
    kl[-1] = -logref
    gain[-1] = float(r_w.max()) - base
    return kl, gain


def trajectory(prob, k_max, init, logref):
    """(KL(mu_k||pi_ref), gain) for k = 0..k_max, exact kernel iteration."""
    order, lr, qs, rej = sorted_kernel_parts(prob)
    lpt = prob["logptilde"][order]
    r_w = lpt - logref
    base = float(r_w.mean())
    if init == "sample":
        mu = qs.copy()
    else:
        inv = np.empty(prob["S"], dtype=np.int64)
        inv[order] = np.arange(prob["S"])
        mu = np.zeros(prob["S"])
        mu[inv[prob["greedy_idx"]]] = 1.0
    kl, gain = [], []
    for k in range(k_max + 1):
        if k:
            mu = mh_step_sorted(mu, qs, lr, rej)
        m = mu > 0
        kl.append(float(mu[m] @ (np.log(mu[m]) - logref)))
        gain.append(float(mu @ r_w) - base)
    return np.array(kl), np.array(gain)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", nargs="+", type=float,
                    default=[0.2, 0.5, 1.0])
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--V", type=int, default=4)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--reps", type=int, default=10,
                    help="replications, averaged pointwise; 10 matches the "
                         "T=10 row of Appendix B")
    ap.add_argument("--k-max", type=int, default=3)
    ap.add_argument("--n-lam", type=int, default=140)
    ap.add_argument("--lam-min", type=float, default=0.05)
    ap.add_argument("--lam-max", type=float, default=40.0)
    # config index of Appendix B's `long` row (V=4, T=10, alpha=0.5), so that
    # the middle panel's policies are literally Figure 4's
    ap.add_argument("--cfg-index", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=20260720)
    ap.add_argument("--tag", default="toy-frontier")
    ap.add_argument("--replot-from", default=None,
                    help="path to a <tag>.npz written by an earlier run; "
                         "skips the ~10 min enumeration and only redraws")
    ap.add_argument("--out-dir", default="results/exp53")
    args = ap.parse_args()

    if args.replot_from:
        z = np.load(args.replot_from)
        n = int(z["n_panels"])
        panels = [{k: z[f"p{i}_{k}"] for k in
                   ("kl_f", "g_f", "kl_s", "g_s", "kl_g", "g_g")}
                  for i in range(n)]
        for i, d in enumerate(panels):
            d["alpha"] = float(z["alphas"][i])
        _plot(panels, args, float(z["logref"]), int(z["j1"]))
        return

    lams = np.exp(np.linspace(np.log(args.lam_min), np.log(args.lam_max),
                              args.n_lam))[::-1]
    lams[np.argmin(np.abs(np.log(lams)))] = 1.0     # put p* exactly on the grid
    j1 = int(np.argmin(np.abs(lams - 1.0)))
    logref = -args.T * np.log(args.V)               # uniform over V^T
    w = [1.0 / args.M] * args.M

    panels, report = [], []
    for a in args.alphas:
        cfg = dict(M=args.M, V=args.V, T=args.T, alpha=a)
        F, S_, G_, acc = [], [], [], []
        for rep in range(args.reps):
            rng = np.random.default_rng([args.seed_base, args.cfg_index, rep])
            prob = build(cfg, rng, w_fixed=w)
            F.append(frontier(prob["logptilde"], lams, logref))
            S_.append(trajectory(prob, args.k_max, "sample", logref))
            G_.append(trajectory(prob, args.k_max, "greedy", logref))
            # stationary acceptance rate, for the text. sorted_kernel_parts
            # already returns the exact per-state rejection probability
            # rej_i = P(proposal from q is rejected | state i), by prefix
            # sums -- O(S log S) rather than the O(S^2) dense kernel.
            order, _, _, rej = sorted_kernel_parts(prob)
            acc.append(float(np.exp(prob["logpstar"][order]) @ (1.0 - rej)))
            print(f"alpha={a} rep {rep + 1}/{args.reps} done", flush=True)
        d = dict(alpha=a,
                 kl_f=np.mean([x[0] for x in F], axis=0),
                 g_f=np.mean([x[1] for x in F], axis=0),
                 kl_s=np.mean([x[0] for x in S_], axis=0),
                 g_s=np.mean([x[1] for x in S_], axis=0),
                 kl_g=np.mean([x[0] for x in G_], axis=0),
                 g_g=np.mean([x[1] for x in G_], axis=0))
        panels.append(d)

        # vertical deficit below the frontier, at each point's own KL
        o = np.argsort(d["kl_f"])
        xf, yf = d["kl_f"][o], d["g_f"][o]
        def deficit(x, y):
            return float(np.interp(x, xf, yf) - y)
        line = [f"alpha={a}  T={args.T} V={args.V} m={args.M}  "
                f"w=({', '.join('%.3f' % x for x in w)})  "
                f"{args.reps} replications, exact enumeration of "
                f"{args.V ** args.T} sequences",
                f"  mean stationary MH acceptance rate: "
                f"{np.mean(acc):.3f}",
                f"  p* (= frontier at lam=1): KL {d['kl_f'][j1]:7.3f}  "
                f"gain {d['g_f'][j1]:+8.3f}",
                "  k :   KL(mu_k||pi_ref)     gain      deficit below the "
                "frontier    [init]"]
        for nm, kk, gg in (("q-sample", d["kl_s"], d["g_s"]),
                           ("argmax  ", d["kl_g"], d["g_g"])):
            for k in range(args.k_max + 1):
                line.append(f"  {k:2d}: {kk[k]:12.3f} {gg[k]:+12.3f} "
                            f"{deficit(kk[k], gg[k]):+22.3f}    [{nm}]")
        line.append(f"  deficit removed by k={args.k_max}: "
                    f"q-init {100*(1-deficit(d['kl_s'][-1], d['g_s'][-1])/deficit(d['kl_s'][0], d['g_s'][0])):5.1f}%   "
                    f"argmax-init {100*(1-deficit(d['kl_g'][-1], d['g_g'][-1])/deficit(d['kl_g'][0], d['g_g'][0])):5.1f}%")
        report.append("\n".join(line))
        print(report[-1] + "\n", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    txt = os.path.join(args.out_dir, f"{args.tag}.txt")
    with open(txt, "w") as f:
        f.write("EXP53 deliverable #1 — enumerable example in reward-KL "
                "space\n")
        f.write("pi_ref = uniform over V^T; r_w = sum_i w_i log(pi_i/pi_ref) "
                "= log ptilde + T log V [nats]\n")
        f.write("frontier = exact tilt pi_ref exp(r_w/lam); lam=1 IS p*. "
                "Chain marginals exact (kernel iteration).\n")
        f.write(f"max KL = T log V = {-logref:.3f} nats (a point mass)\n\n")
        f.write("\n\n".join(report) + "\n")
    print(f"wrote {txt}")
    npz = os.path.join(args.out_dir, f"{args.tag}.npz")
    store = dict(n_panels=len(panels), logref=logref, j1=j1,
                 alphas=np.array([d["alpha"] for d in panels]))
    for i, d in enumerate(panels):
        for k in ("kl_f", "g_f", "kl_s", "g_s", "kl_g", "g_g"):
            store[f"p{i}_{k}"] = d[k]
    np.savez(npz, **store)
    print(f"wrote {npz}")
    _plot(panels, args, logref, j1)


def _plot(panels, args, logref, j1):
    """Main panel plus a zoom inset.

    The two trajectories live on very different scales: the argmax-init chain
    starts at the maximum possible divergence, T log|V| = 13.86 nats, and
    travels most of the axis, while the q-init chain moves by a fraction of a
    nat. On shared axes the second is a smudge. The inset zooms on the region
    the two share at the end -- q, p*, and both chains' last steps -- which is
    where the question "does the correction move towards the frontier" is
    actually decided.
    """
    import matplotlib
    matplotlib.use("Agg")
    # Type 42 (TrueType) rather than matplotlib's default Type 3, which many
    # venues reject and which does not embed cleanly in a LaTeX PDF.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    C = dict(front="#111111", star="#F58518", q="#54A24B",
             traj_s="#E45756", traj_g="#7B5CC4")
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 4.4))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, panels):
        def draw(a, annotate):
            a.plot(d["kl_f"], d["g_f"], color=C["front"], lw=2, zorder=3,
                   label="Pareto frontier (exact)")
            a.plot(d["kl_g"], d["g_g"], "o--", color=C["traj_g"], ms=5,
                   lw=1.5, zorder=5,
                   label="MH from argmax-MOD, $k=0..%d$" % args.k_max)
            a.plot(d["kl_s"], d["g_s"], "o-", color=C["traj_s"], ms=5, lw=1.7,
                   zorder=6, label="MH from $q$, $k=0..%d$" % args.k_max)
            a.plot([d["kl_s"][0]], [d["g_s"][0]], "s", color=C["q"], ms=9,
                   zorder=7, label="$q$ (local MOD)")
            a.plot([d["kl_f"][j1]], [d["g_f"][j1]], "*", color=C["star"],
                   ms=17, mec="k", mew=0.6, zorder=8,
                   label=r"$p^\star$ (frontier at $\lambda=1$)")
            if annotate:
                # only a few k: the points pile up as the chain converges, so
                # labelling every step makes the tail unreadable
                lab_ks = sorted({0, 1, 2, args.k_max})
                for kk, gg, col, dy in ((d["kl_s"], d["g_s"], C["traj_s"], -12),
                                        (d["kl_g"], d["g_g"], C["traj_g"], 7)):
                    for k in lab_ks:
                        a.annotate(f"$k$={k}" if k in (0, args.k_max)
                                   else f"{k}",
                                   xy=(kk[k], gg[k]), xytext=(4, dy),
                                   textcoords="offset points", fontsize=7.5,
                                   color=col)

        draw(ax, annotate=False)
        ax.annotate("$k$=0", xy=(d["kl_g"][0], d["g_g"][0]),
                    xytext=(-26, -12), textcoords="offset points",
                    fontsize=7.5, color=C["traj_g"])
        ax.axvline(-logref, color="#999999", lw=0.8, ls=":")
        ax.set_title(r"$\alpha$ = %g" % d["alpha"], fontsize=11, loc="left")
        ax.set_xlabel(r"KL$(\pi\,\|\,\pi_{\mathrm{ref}})$  [nats]",
                      fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8.5)

        # --- zoom: the q chain, p*, and wherever the argmax chain ends up ---
        xs = np.concatenate([d["kl_s"], [d["kl_f"][j1]], d["kl_g"][-1:]])
        ys = np.concatenate([d["g_s"], [d["g_f"][j1]], d["g_g"][-1:]])
        mx = max(float(np.ptp(xs)), 1e-3) * 0.30
        my = max(float(np.ptp(ys)), 1e-3) * 0.30
        ins = ax.inset_axes([0.53, 0.10, 0.44, 0.42],
                            xlim=(xs.min() - mx, xs.max() + mx),
                            ylim=(ys.min() - my, ys.max() + my))
        draw(ins, annotate=True)
        ins.tick_params(labelsize=6.5)
        ins.grid(alpha=0.2, lw=0.4)
        ins.set_facecolor("#fbfbfa")
        ax.indicate_inset_zoom(ins, edgecolor="#666666", lw=0.8, alpha=0.9)

    axes[0].set_ylabel(r"$\mathbb{E}[r_w]-\mathbb{E}_{\pi_{\mathrm{ref}}}"
                       r"[r_w]$  [nats]", fontsize=10)
    h, la = axes[0].get_legend_handles_labels()
    fig.legend(h[:5], la[:5], loc="lower center", ncol=5, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(args.out_dir, f"{args.tag}.{ext}")
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
