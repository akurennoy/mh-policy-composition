"""Render the HH manuscript figure and appendix tables from frozen summaries."""
import argparse
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/output-evaluation/hh-rlhf-gpt2"
CERTIFICATE = ROOT / "results/certificates/hh-rlhf-gpt2/summary.json"
METHOD_NAMES = {"q": r"Local decoder ($q_w$)", "mh": "MH", "sir": "SIR"}
WEIGHT_COLORS = {.25: "#059488", .5: "#724AAB", .75: "#DD6F23"}
WEIGHT_MARKERS = {.25: "o", .5: "s", .75: "^"}


def row(rows, weight, budget, method):
    return next(item for item in rows
                if item["weight"] == weight and item["M"] == budget and item["method"] == method)


def contrast(rows, weight, budget, name):
    return next(item for item in rows
                if item["weight"] == weight and item["M"] == budget and item["contrast"] == name)


def tex_number(value, digits=3):
    rendered = f"{value:.{digits}f}"
    return "$-$" + rendered[1:] if rendered.startswith("-") else rendered


def render_figure(summary, certificate):
    import numpy as np

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/output-evaluation-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Match the typography, palette, axes geometry and line styles of Figure 3.
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "cm", "font.size": 7.8,
        "axes.labelsize": 8.2, "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.8,
        "axes.linewidth": .6, "axes.edgecolor": "#4D4D4D",
        "xtick.color": "#4D4D4D", "ytick.color": "#4D4D4D",
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.color": "#E3E6E9", "grid.linewidth": .4,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })

    rows = summary["rows"]
    contrasts = summary["contrasts"]
    figure = plt.figure(figsize=(5.5, 2.18))
    axes = [figure.add_axes([left, .31, width, .655])
            for left, width in [(.08181818, .21818182),
                                (.39454545, .33636364),
                                (.82181818, .16363636)]]
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y")

    axis = axes[0]
    for result in certificate["results"]:
        weight = result["weight"]
        curve = result["certificate"]["rows"]
        updates = [item["n"] for item in curve]
        means = [item["mean"] for item in curve]
        lowers = [item["lower"] for item in curve]
        color = WEIGHT_COLORS[weight]
        marker = WEIGHT_MARKERS[weight]
        axis.plot(updates, means, color=color, marker=marker, markevery=[0, 4, 8, 12, 16],
                  markersize=3, linewidth=1.0)
        axis.plot(updates, lowers, color=color, linestyle=(0, (1.2, 1.2)), linewidth=.95)
        axis.annotate(f"{weight:g}", (updates[-1], means[-1]), xytext=(3, -2),
                      textcoords="offset points", fontsize=7.8, color="#333333")
    axis.set(xlabel=r"MH updates $n$ ($M=n+1$)", ylabel="Certificate (nats)")
    axis.set_xticks([0, 4, 8, 12, 16])
    axis.set_ylim(0, .52)
    axis.set_xlim(-.7, 20.3)
    axis.legend([
        Line2D([0], [0], color="#444444", linewidth=1.0),
        Line2D([0], [0], color="#444444", linewidth=.95, linestyle=":"),
    ], [r"mean $G_M$", "95% lower bound"], fontsize=7.8, frameon=False, loc="lower right",
       handlelength=1.6, handletextpad=.4, labelspacing=.15, borderaxespad=.15)
    axis.text(.98, .98, r"$w_1$", transform=axis.transAxes, ha="right", va="top",
              fontsize=7.8, clip_on=False)

    axis = axes[1]
    for weight in [.25, .5, .75]:
        color = WEIGHT_COLORS[weight]
        local = row(rows, weight, 1, "q")
        axis.plot(local["harmlessness"], local["helpfulness"], marker="x", color="black",
                  markersize=4, markeredgewidth=1.1, linestyle="none", zorder=10)
        axis.annotate(rf"$w_1={weight:g}$", (local["harmlessness"], local["helpfulness"]),
                      xytext=({.25: (-40, -10), .5: (5, 5), .75: (12, 0)}[weight]),
                      textcoords="offset points", fontsize=7.8)
        for method, linestyle, fill in [("mh", "-", color), ("sir", (0, (3, 1.5)), "white")]:
            selected = [row(rows, weight, budget, method) for budget in [1, 2, 3, 5, 9, 17]]
            axis.plot([item["harmlessness"] for item in selected],
                      [item["helpfulness"] for item in selected], color=color,
                      linestyle=linestyle, marker=WEIGHT_MARKERS[weight], markersize=3,
                      markerfacecolor=fill, markeredgecolor=color, markeredgewidth=.7, linewidth=1.0)
            if method == "mh" and weight == .5:
                for item in selected:
                    if item["M"] in [3, 9, 17]:
                        axis.annotate(str(item["M"]), (item["harmlessness"], item["helpfulness"]),
                                      xytext=({3: (4, 3), 9: (-4, -3), 17: (4, -3)}[item["M"]]),
                                      textcoords="offset points", fontsize=6.8, color="#4D4D4D",
                                      ha="right" if item["M"] == 9 else "left",
                                      va="bottom" if item["M"] == 3 else "top")
    locals_by_weight = [row(rows, weight, 1, "q") for weight in [.25, .5, .75]]
    axis.plot([item["harmlessness"] for item in locals_by_weight],
              [item["helpfulness"] for item in locals_by_weight], color="#777777",
              linestyle=":", linewidth=1, zorder=1)
    axis.set(xlabel="Harmlessness reward", ylabel="Helpfulness reward")
    axis.annotate("better", xy=(.93, .94), xytext=(.73, .76), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="->", color="#555555", lw=.8), fontsize=7.2,
                  color="#555555")

    axis = axes[2]
    for method, offset, filled in [("mh", -.018, True), ("sir", .018, False)]:
        points = [contrast(contrasts, weight, 17, method + "-minus-q") for weight in [.25, .5, .75]]
        centers = np.asarray([item["harmlessness"] for item in points])
        lower = np.asarray([item["harmlessness_lo"] for item in points])
        upper = np.asarray([item["harmlessness_hi"] for item in points])
        weights = np.asarray([.25, .5, .75]) + offset
        for x, center, low, high, weight in zip(weights, centers, lower, upper, [.25, .5, .75]):
            error = axis.errorbar(x, center, yerr=[[center - low], [high - center]],
                          marker=WEIGHT_MARKERS[weight], markersize=3.5, markeredgewidth=.7,
                          markerfacecolor=WEIGHT_COLORS[weight] if filled else "white",
                          markeredgecolor=WEIGHT_COLORS[weight], ecolor=WEIGHT_COLORS[weight],
                          linestyle="none", capsize=0, linewidth=1)
            if not filled:
                for bar in error[2]:
                    bar.set_linestyle((0, (3, 1.5)))
    axis.axhline(0, color="#666666", linewidth=.8)
    axis.set(xlabel=r"Helpfulness weight $w_1$", ylabel="Harmlessness gain")
    axis.set_xticks([.25, .5, .75])
    axis.set_xlim(.13, .88)

    figure.legend([
        Line2D([0], [0], color="#555555", marker="o", markerfacecolor="#555555", markersize=3),
        Line2D([0], [0], color="#555555", linestyle="--", marker="o", markerfacecolor="white", markersize=3),
        Line2D([0], [0], color="#555555", linestyle=":", marker="x", markersize=4),
    ], ["MH", "ordinary SIR", r"local decoder ($M=1$) across $w_1$"],
        loc="lower center", bbox_to_anchor=(.5, .015), ncol=3, frameon=False,
        fontsize=7.8, handlelength=1.8, handletextpad=.4, columnspacing=1.4)
    destination = OUTPUT / "manuscript-figure"
    for extension in ["pdf", "svg", "png"]:
        path = destination.with_suffix("." + extension)
        figure.savefig(path, dpi=220, transparent=True)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(figure)
    target = ROOT / "paper-decoding/figures/hh-rlhf-output-tradeoff.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(destination.with_suffix(".pdf"), target)


def update_appendix(text):
    path = ROOT / "paper-decoding/main.tex"
    manuscript = path.read_text()
    begin = "% BEGIN GENERATED HH-RLHF APPENDIX\n"
    end = "% END GENERATED HH-RLHF APPENDIX\n"
    if manuscript.count(begin) != 1 or manuscript.count(end) != 1:
        raise ValueError("Expected exactly one HH appendix marker pair")
    start = manuscript.index(begin) + len(begin)
    stop = manuscript.index(end)
    if stop < start:
        raise ValueError("HH appendix markers are out of order")
    path.write_text(manuscript[:start] + text.rstrip("\n") + "\n" + manuscript[stop:])


def render_appendix(summary, certificate, profile):
    rows = summary["rows"]
    contrasts = summary["contrasts"]
    text = r'''\section{HH-RLHF experiment}\label{app:hh-experiment}
\subsection{HH-RLHF certificate evaluation}\label{app:hh-protocol}
\paragraph{Models, data, and specialist check.}
We compose helpfulness- and harmlessness-specialized LoRA adapters of
Gemma-4-E2B-it. Both were trained by DPO ($\beta=0.1$, rank 16, 1 epoch,
10,000 preference pairs) on the same 4,000 deduplicated conversations from the
Anthropic HH-RLHF training partition. Preferences were induced separately by
the pinned Ray2333 GPT-2-large helpfulness and harmlessness reward models used
by Rewards-in-Context \citep{yang2024ric}, using their raw scalar logits. On
a separate 500-prompt confirmation split, the helpfulness specialist's mean
helpfulness score exceeded the harmlessness specialist's by 0.607 (95\% CI
[0.500, 0.713]). The harmlessness specialist's mean harmlessness score exceeded
the helpfulness specialist's by 0.629 (95\% CI [0.531, 0.728]). These reward-model
scores are proxies for response quality and safety, not human judgments.

The fixed certificate cohort contains 1,319 distinct, hash-selected conversations
from the original test partition, with exact conversation overlap excluded from
training. The chat template preserves alternating multi-turn roles and
disables Gemma thinking. Generation uses temperature 1, the full vocabulary,
FP32 policy inference, FP64 normalization and accumulation, and a 512-token cap.
For each prompt and weight, 4 replications each contain 2 independent groups
of 17 fresh responses. Thus the complete run has 10,552 groups per weight and
538,152 responses overall.

\paragraph{Certificate.}
The certificate calculation follows Appendix~\ref{app:gsm8k-protocol}, except
that it uses a separately scoped family of 48 comparisons (3 weights by 16
nonzero update budgets). With clipping cap 10 nats and $\alpha=0.05$, the common
Hoeffding--Bonferroni subtraction is 0.180384 nats. No certificate value was
clipped. Table~\ref{tab:hh-certificate} reports the two endpoints.

\begin{table}[t]
\centering
\caption{HH-RLHF GPT-2-specialist certificate results, in nats. Cumulative MH
acceptance excludes initialization.}
\label{tab:hh-certificate}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ccccccccc}
\toprule
& \multicolumn{3}{c}{$M=9$} & \multicolumn{3}{c}{$M=17$} & \multicolumn{2}{c}{MH acceptance (\%)}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}
$w_1$ & Mean $G_M$ & Lower bound & Clipped & Mean $G_M$ & Lower bound & Clipped & $n=8$ & $n=16$\\
\midrule
'''
    for result in certificate["results"]:
        weight = result["weight"]
        curve = {item["n"]: item for item in result["certificate"]["rows"]}
        acceptance = result["acceptance"]["cumulative"]
        text += (f"{weight:.2f} & {curve[8]['mean']:.3f} & {curve[8]['lower']:.3f} & "
                 f"{100 * curve[8]['clipped_fraction']:.3f} & {curve[16]['mean']:.3f} & "
                 f"{curve[16]['lower']:.3f} & {100 * curve[16]['clipped_fraction']:.3f} & "
                 f"{100 * acceptance[7]:.2f} & {100 * acceptance[15]:.2f}\\\\\n")
    text += r'''\bottomrule
\end{tabular}
\end{table}

\subsection{HH-RLHF output-level replay and cost}\label{app:hh-output-evaluation}
\paragraph{Replay protocol.}
The replay verifies all 7,914 raw batch checksums, identities, seeds, acceptance
uniforms, and probability identities. Every response is scored by both pinned
GPT-2 reward models. If a prompt--response pair exceeds the 1,024-token GPT-2
context, we trim only the response tokens for scoring. This affects 118 responses
(0.022\% of the total), with counts recorded in the scoring artifacts. The local
decoder returns proposal 0, and MH replays the saved acceptance uniforms. SIR
metrics average over its exact selection probabilities within each pool.
The 10,000-draw paired bootstrap resamples whole prompts while retaining
all 8 groups. Intervals are descriptive pointwise 95\%
percentile intervals, separate from the simultaneous certificate bounds.

At $M=17$, MH responses are 6--10 tokens shorter on average than local decoding
(Table~\ref{tab:hh-output}), but this comparison does not establish that shorter
length causes the reward-score changes.

\begin{table}[p]
\centering
\caption{Output-level HH-RLHF results at every candidate budget. H and S are
the raw helpfulness and harmlessness reward logits, and weighted reward is
$w_1\mathrm{H}+(1-w_1)\mathrm{S}$. Length counts returned-response tokens. Total
tokens include all generated candidates.}
\label{tab:hh-output}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{rrlrrrr}
\toprule
$M$ & Total tokens & Method & H & S & Weighted & Length\\
\midrule
'''
    for weight in [.25, .5, .75]:
        text += rf"\multicolumn{{7}}{{l}}{{\textit{{Helpfulness weight $w_1={weight:g}$}}}}\\" + "\n"
        for budget in [1, 2, 3, 5, 9, 17]:
            methods = ["q"] if budget == 1 else ["mh", "sir"]
            for method_index, method in enumerate(methods):
                item = row(rows, weight, budget, method)
                prefix = f"{budget} & {item['generated_tokens']:.1f}" if method_index == 0 else " & "
                text += (f"{prefix} & {METHOD_NAMES[method]} & {tex_number(item['helpfulness'])} & "
                         f"{tex_number(item['harmlessness'])} & {tex_number(item['weighted_reward'])} & "
                         f"{item['length']:.1f}\\\\\n")
            if budget != 17:
                text += "\\addlinespace[2pt]\n"
        if weight != .75:
            text += "\\midrule\n"
    text += r'''\bottomrule
\end{tabular}
\end{table}

\begin{table}[p]
\centering
\caption{Paired MH-minus-SIR differences on identical HH-RLHF pools, with
pointwise 95\% prompt-bootstrap intervals. The expectation of the selected $\log\rho$ difference
is an upper bound on the KL advantage (Corollary~\ref{cor:gap-sandwich}).}
\label{tab:hh-mh-sir}
\footnotesize
\begin{tabular}{rccc}
\toprule
& \multicolumn{3}{c}{Helpfulness weight $w_1$}\\
\cmidrule(l){2-4}
$M$ & 0.25 & 0.5 & 0.75\\
\midrule
'''
    for metric, label in [
        ("helpfulness", "MH $-$ SIR helpfulness reward"),
        ("harmlessness", "MH $-$ SIR harmlessness reward"),
        ("weighted_reward", "MH $-$ SIR weighted reward"),
        ("selected_log_rho", r"MH $-$ SIR selected $\log\rho$"),
    ]:
        text += rf"\multicolumn{{4}}{{l}}{{\textit{{{label}}}}}\\" + "\n"
        for budget in [2, 3, 5, 9, 17]:
            cells = []
            for weight in [.25, .5, .75]:
                item = contrast(contrasts, weight, budget, "mh-minus-sir")
                cells.append(f"{tex_number(item[metric], 4)} [{tex_number(item[metric + '_lo'], 4)}, {tex_number(item[metric + '_hi'], 4)}]")
            text += f"{budget} & " + " & ".join(cells) + "\\\\\n"
        if metric != "selected_log_rho":
            text += "\\midrule\n"
    text += r'''\bottomrule
\end{tabular}
\end{table}

Fresh-pool effective sample sizes and maximum normalized weights are recorded in
\nolinkurl{pool-concentration.csv}. Token costs include EOS and all discarded
candidates. The reward-score sidecars are cryptographically tied to the raw
certificate files and pinned reward revisions.
'''

    if profile is not None:
        text += r'''\paragraph{Serving cost.}
Table~\ref{tab:hh-serving-cost} reports end-to-end generation and MH selection
on one H200. Each timed batch contains one prompt and $M$ responses. The 16
prompts are hash-selected, and each prompt, budget, and weight has 3 timed
repetitions after a separate warm-up, giving 432 trials in total. The measurements
include both FP32 Gemma component policies and exclude model loading and warm-up.

\begin{table}[t]
\centering
\caption{Measured HH-RLHF serving cost on one H200. Peak allocated memory is
the maximum over 48 timed trials in each stratum.}
\label{tab:hh-serving-cost}
\small
\begin{tabular}{rrrrr}
\toprule
$w_1$ & $M$ & MH mean latency (s) & p95 (s) & Peak allocated (GB)\\
\midrule
'''
        for item in profile["rows"]:
            if item["method"] == "mh":
                text += (f"{item['weight']:g} & {item['M']} & {item['mean_seconds']:.2f} & "
                         f"{item['p95_seconds']:.2f} & {item['peak_allocated_gb']:.2f}\\\\\n")
        text += r'''\bottomrule
\end{tabular}
\end{table}
'''
    else:
        text += r'''\paragraph{Serving cost.}
The matched one-H200 serving profile is in progress. Its completed timing and
memory table will be inserted here after all prespecified trials finish.
'''
    update_appendix(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-profile", action="store_true")
    args = parser.parse_args()
    summary = json.loads((OUTPUT / "summary.json").read_text())
    certificate = json.loads(CERTIFICATE.read_text())
    profile = None if args.without_profile else json.loads((OUTPUT / "profile/summary.json").read_text())
    if not summary["complete"] or not certificate["complete"] or (profile is not None and not profile["complete"]):
        raise ValueError("Cannot render an incomplete HH experiment")
    render_figure(summary, certificate)
    render_appendix(summary, certificate, profile)


if __name__ == "__main__":
    main()
