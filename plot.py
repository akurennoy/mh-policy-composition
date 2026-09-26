import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KS = [0, 1, 2, 3, 5, 8, 12, 20, 32, 50]
CONFIGS = ["base", "peaky", "flat", "short", "long"]
LABELS = {
    "base":  "base (V=4, T=6, α=0.5)",
    "peaky": "peaky (α=0.2)",
    "flat":  "flat (α=1.0)",
    "short": "short (T=3)",
    "long":  "long (T=10)",
}
COLORS = {
    "base": "#2a78d6", "peaky": "#008300", "flat": "#e87ba4",
    "short": "#eda100", "long": "#1baf7a",
}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
FLOOR = 1e-7

rows = list(csv.DictReader(open("results/results.csv")))


def mean_curve(cfg, init, col):
    out = []
    for k in KS:
        v = [float(r[col]) for r in rows
             if r["config"] == cfg and r["init"] == init and int(r["k"]) == k]
        v = [x for x in v if not np.isnan(x)]
        out.append(np.mean(v) if v else np.nan)
    return np.array(out)


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
fig.patch.set_facecolor(SURFACE)

for ax, init, title in zip(
        axes, ["sample", "greedy"],
        ["chain init: greedy-MOD sample", "chain init: argmax-MOD sequence"]):
    ax.set_facecolor(SURFACE)
    for cfg in CONFIGS:
        y = mean_curve(cfg, init, "kl_exact")
        m = y > FLOOR
        ax.plot(np.array(KS)[m], y[m], color=COLORS[cfg], lw=2,
                marker="o", ms=6, label=LABELS[cfg] if init == "sample" else None)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("log")
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("MH correction steps n", color=INK)
    ax.set_title(title, color=INK, fontsize=11)
    ax.grid(axis="y", color="#e6e5e2", lw=0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    for s in ax.spines.values():
        s.set_color("#d8d7d3")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("KL(sampler ‖ p*)  [nats]", color=INK)
axes[0].set_ylim(bottom=FLOOR)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=[0, 0.02, 1, 1])
fig.savefig("results/kl_vs_k.png", dpi=200, bbox_inches="tight",
            facecolor=SURFACE)
print("saved results/kl_vs_k.png")
