"""Build the synthesis figures from frozen local inputs."""

import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
from build_running_example import build as build_running_example
import plot_finite_budget as fb
from matplotlib.patches import Rectangle
from plot_finite_budget import COLORS, MARKERS, build as build_finite_budget
from plot_recorded_pool import build as build_recorded_pool

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
DATA = FIGURES / "data"
CONFIGS = ("base", "peaky", "flat", "short", "long")
INK, MUTED, GRID = "#202327", "#67717C", "#E2E5E8"
BLUE, ORANGE = COLORS["base"], COLORS["peaky"]
MH_LIGHT, SIR_LIGHT = "#8fb3e0", "#eeb08f"
SIR_DASH = (0, (3.2, 1.6))
CERT_DOT = (0, (1.0, 1.6))


def run(*args):
    result = subprocess.run(args, check=True, text=True, capture_output=True)
    return result.stdout


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.1, "legend.frameon": False,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.55, "lines.linewidth": 0.95,
        "lines.markersize": 3.4, "lines.markeredgewidth": 0.7,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "hatch.linewidth": 0.4,
        "legend.handlelength": 1.65, "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.85, "legend.labelspacing": 0.28,
    })


def tidy(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(pad=2, labelcolor=INK)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    for spine in ax.spines.values():
        spine.set_color(MUTED)


def read_csv(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def check_bounds(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = fig.bbox
    outside = []
    hidden_ticks = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lower, upper = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if not lower <= tick.get_loc() <= upper:
                    hidden_ticks.update((id(tick.label1), id(tick.label2)))
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text() or id(text) in hidden_ticks:
            continue
        box = text.get_window_extent(renderer)
        if not frame.contains(box.x0 + 0.3, box.y0 + 0.3) or not frame.contains(box.x1 - 0.3, box.y1 - 0.3):
            outside.append(text.get_text())
    if outside:
        raise RuntimeError(f"{name}: text outside figure: {outside}")


def save(fig, name):
    check_bounds(fig, name)
    pdf = FIGURES / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(FIGURES / f"{name}.png", dpi=240)
    plt.close(fig)
    fonts = run("pdffonts", str(pdf))
    if "Type 3" in fonts:
        raise RuntimeError(f"{name}: Type 3 font")
    run("pdftocairo", "-png", "-gray", "-singlefile", "-r", "180", str(pdf), str(FIGURES / f"{name}-gray"))
    print(f"Built {pdf.name}")


def method_overview():
    build_running_example(FIGURES)
    with tempfile.TemporaryDirectory(prefix="synthesis-overview-") as directory:
        directory = Path(directory)
        run("tectonic", "--keep-logs", "--outdir", str(directory), str(FIGURES / "method-overview.tex"))
        log = (directory / "method-overview.log").read_text()
        for warning in ("Overfull", "Underfull", "LaTeX Font Warning", "Missing character"):
            if warning in log:
                raise RuntimeError(f"Overview: {warning}")
        pdf = directory / "method-overview.pdf"
        if "Type 3" in run("pdffonts", str(pdf)):
            raise RuntimeError("Overview: Type 3 font")
        shutil.copy2(pdf, FIGURES / pdf.name)
    pdf = FIGURES / "method-overview.pdf"
    run("pdftocairo", "-png", "-singlefile", "-r", "240", str(pdf), str(FIGURES / "method-overview"))
    run("pdftocairo", "-png", "-gray", "-singlefile", "-r", "180", str(pdf), str(FIGURES / "method-overview-gray"))
    run("pdftocairo", "-svg", str(pdf), str(FIGURES / "method-overview.svg"))
    print(f"Built {pdf.name}")


def gsm8k_values():
    rows = read_csv("gsm8k_objective_curve.csv")
    certificate = json.loads((DATA / "gsm8k_certificate.json").read_text())
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2, 4, 8, 16]
    assert all(int(r["rollouts"]) == int(r["iteration"]) + 1 for r in rows)
    for row in rows:
        saved = certificate["rows"][int(row["iteration"])]
        assert abs(float(row["certificate_lower"]) - saved["lower"]) < 1e-12
    return rows, certificate


def gsm8k_panel(ax, appendix=False):
    rows, certificate = gsm8k_values()
    x = np.array([int(r["rollouts"]) for r in rows])
    for method, color, marker, line, fill in (("sir", ORANGE, "s", SIR_DASH, "white"),
                                             ("mh", BLUE, "o", "-", BLUE)):
        lower = np.array([float(r[f"{method}_lower"]) for r in rows])
        upper = np.array([float(r[f"{method}_upper"]) for r in rows])
        if method == "mh":
            ax.fill_between(x, lower, upper, color=MH_LIGHT, alpha=0.30, linewidth=0, zorder=1)
        else:
            ax.fill_between(x, lower, upper, facecolor="none", edgecolor=SIR_LIGHT,
                            hatch="//", linewidth=0, zorder=2)
        ax.plot(x, [float(r[method]) for r in rows], color=color, linestyle=line, marker=marker,
                markerfacecolor=fill, markeredgecolor=color, label=f"{method.upper()} fit", zorder=4)
    budgets = [r["pool_size"] for r in certificate["rows"]]
    if appendix:
        ax.plot(budgets, [r["mean"] for r in certificate["rows"]], color=MUTED,
                linestyle=(0, (4, 1.5, 1, 1.5)), label="Certificate mean", zorder=2)
    ax.plot(budgets, [r["lower"] for r in certificate["rows"]], color=INK,
            linestyle=CERT_DOT, linewidth=1.05, label="95% lower bound", zorder=3)
    ax.set_xlim(0.5, 17.5)
    ax.set_ylim(-0.08, 3.2)
    ax.set_xticks([1, 5, 9, 13, 17])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel(r"Candidate budget $M$", labelpad=3)
    ax.set_ylabel("Objective gain (nats)", labelpad=3)
    tidy(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("MH fit"), labels.index("SIR fit")]
    order += [i for i in range(len(labels)) if i not in order]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper center", bbox_to_anchor=(0.5, -0.34 if not appendix else -0.24),
              ncol=2 if appendix else 1, borderaxespad=0, handlelength=1.65)
    ax.set_title("GSM8K consensus gain", pad=7)
    if appendix:
        ax.text(0.02, 0.96, "16 fixed prompts", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)


def update_axis(ax, ylim, xlim=(0.85, 60), ticks=None):
    ticks = [n + 1 for n in fb.NS] if ticks is None else list(ticks)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(m) for m in ticks])
    ax.set_yticks([1, 1e-3, 1e-6, 1e-9, 1e-12])
    ax.set_xlabel(r"Candidate budget $M$", labelpad=3)
    ax.set_ylabel("KL to target (nats)", labelpad=3)
    fb.tidy(ax)


def greedy():
    rows = read_csv("greedy_init_kl.csv")
    reference = read_csv("theorem1_kl_vs_M_mean.csv")
    budgets = np.array(fb.NS) + 1
    width, height = 5.5, 1.90
    left, bottom, panel_width, panel_height, gap = 0.55, 0.60, 0.90, 1.10, 0.10
    thin = 0.6
    # Budgets 3 and 4 sit 4 pt apart in a 0.9 in panel, where full-size markers nearly touch.
    small, edge = 0.75, 0.45

    def soft(color):
        return tuple(1 - 0.8 * (1 - channel) for channel in matplotlib.colors.to_rgb(color))

    with matplotlib.rc_context(fb.style() | fb.MARKER_STYLE):
        fig = plt.figure(figsize=(width, height))
        for index, (config, label) in enumerate(zip(CONFIGS, fb.CONFIG_LABELS)):
            ax = fig.add_axes([(left + index * (panel_width + gap)) / width, bottom / height,
                               panel_width / width, panel_height / height])
            selected = [r for r in rows if r["config"] == config]
            m = np.array(sorted({int(float(r["M"])) for r in selected}))
            np.testing.assert_array_equal(m, budgets)
            means = np.array([np.mean([float(r["kl_greedy"]) for r in selected
                                       if int(float(r["M"])) == budget]) for budget in m])
            proposal = [r for r in reference if r["config"] == config]
            np.testing.assert_array_equal([int(r["M"]) for r in proposal], budgets)
            start = np.array([float(r["kl_mh_stable"]) for r in proposal])
            keep, keep_start = means > 1e-12, start > 1e-12
            ax.plot(m[keep_start], start[keep_start], color=soft(COLORS[config]), linewidth=thin,
                    zorder=2)
            ax.plot(m[keep], means[keep], color=COLORS[config], marker=MARKERS[config],
                    markersize=small * fb.SIZES[config], markeredgewidth=edge,
                    markerfacecolor=COLORS[config], markeredgecolor=COLORS[config], zorder=4)
            # The display floor is the axis itself. Narrow panels label four
            # budgets; the markers show all ten.
            update_axis(ax, (1e-12, 60), xlim=(0.72, 71), ticks=(1, 3, 9, 51))
            ax.set_xlabel("")
            if index:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            ax.set_title(label, fontsize=8.2, fontweight="normal", pad=4)
        centre = (left + 2.5 * panel_width + 2 * gap) / width
        fig.text(centre, 0.305 / height, r"Candidate budget $M$", ha="center", va="center", fontsize=8.2)
        # Mathtext is set up to 1 pt higher than plain text, so the empty math
        # group keeps both key labels on one baseline.
        starts = [Line2D([], [], color=fb.GRAY, marker="o", markersize=small * fb.SIZES["base"],
                         markeredgewidth=edge, label="MH from greedy decode${}$"),
                  Line2D([], [], color=fb.GRAY, linewidth=thin, label=r"MH from $q_w$")]
        fig.legend(handles=starts, loc="lower center", bbox_to_anchor=(centre, 0.03 / height), ncol=2,
                   borderaxespad=0, borderpad=0, handlelength=1.8, columnspacing=1.6)
        save(fig, "greedy-initialization")


def gsm8k_appendix():
    fig, ax = plt.subplots(figsize=(4.1, 2.65))
    fig.subplots_adjust(left=0.15, right=0.985, top=0.9, bottom=0.31)
    gsm8k_panel(ax, appendix=True)
    fig.text(0.55, 0.03, "Pointwise 95% bands exclude density-fitting bias", ha="center", fontsize=7.2)
    save(fig, "gsm8k-objective")


def frontier():
    with np.load(DATA / "toy-frontier.npz", allow_pickle=False) as saved:
        count = int(saved["n_panels"])
        target_index = int(saved["j1"])
        panels = [{key: saved[f"p{i}_{key}"] for key in ("kl_f", "g_f", "kl_s", "g_s", "kl_g", "g_g")}
                  for i in range(count)]
        alphas = saved["alphas"]
    assert count == 3
    width, height = 5.5, 3.36
    lefts, panel_width = (0.55, 2.29, 4.03), 1.42
    rows = ((2.14, 0.93), (0.52, 1.31))
    greedy_color = COLORS["peaky"]
    triangle = fb.MARKER_STYLE["lines.markersize"] * 1.25
    star = dict(marker="*", markersize=6.6, color=fb.INK, markeredgecolor="white",
                markeredgewidth=0.4, linestyle="none")
    cross = dict(marker="X", markersize=4.2, color=fb.INK, markeredgecolor="white",
                 markeredgewidth=0.5, linestyle="none")
    with matplotlib.rc_context(fb.style() | fb.MARKER_STYLE):
        fig = plt.figure(figsize=(width, height))
        axes = np.array([[fig.add_axes([left / width, bottom / height, panel_width / width,
                                        tall / height]) for left in lefts]
                         for bottom, tall in rows])
        cut_markers = []
        for column, (panel, alpha) in enumerate(zip(panels, alphas)):
            top, zoom = axes[:, column]
            target = (panel["kl_f"][target_index], panel["g_f"][target_index])
            xs = np.concatenate([panel["kl_s"], [target[0]], panel["kl_g"][-1:]])
            ys = np.concatenate([panel["g_s"], [target[1]], panel["g_g"][-1:]])
            dx, dy = max(float(np.ptp(xs)), 1e-3) * 0.3, max(float(np.ptp(ys)), 1e-3) * 0.2
            x0, x1, y0, y1 = xs.min() - dx, xs.max() + dx, ys.min() - dy, ys.max() + dy
            enlarged = ((panel["kl_g"] >= x0) & (panel["kl_g"] <= x1)
                        & (panel["g_g"] >= y0) & (panel["g_g"] <= y1))
            # The greedy chain enters the enlarged region once and stays, so each of
            # its markers is drawn in exactly one row.
            assert not enlarged[0] and enlarged[-1] and (np.diff(enlarged.astype(int)) >= 0).all()
            for ax in (top, zoom):
                ax.plot(panel["kl_f"], panel["g_f"], color=fb.GUIDE, linewidth=1.0, zorder=2)
                fb.tidy(ax)

            # Markers inside the box would pile up at this scale; the row below shows them.
            top.plot(panel["kl_s"], panel["g_s"], color=BLUE, zorder=4)
            top.plot(panel["kl_g"], panel["g_g"], color=greedy_color, zorder=3)
            top.plot(panel["kl_g"][~enlarged], panel["g_g"][~enlarged], color=greedy_color, marker="^",
                     markersize=triangle, markerfacecolor=greedy_color, linestyle="none", zorder=3)
            top.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=fb.INK,
                                    linewidth=0.6, zorder=7))
            top.annotate(r"$n=0$", (panel["kl_g"][0], panel["g_g"][0]), xytext=(4, -6),
                         textcoords="offset points", ha="right", va="top", fontsize=7.8)
            top.set_title(rf"$\alpha={alpha:g}$", fontsize=8.2, pad=5)
            top.set_xlim(-0.3, 14.8)
            top.set_xticks([0, 5, 10])
            top.set_ylim(bottom=0)
            top.yaxis.set_major_locator(MaxNLocator(nbins=3))

            zoom.plot(panel["kl_s"], panel["g_s"], color=BLUE, marker="o", markerfacecolor=BLUE,
                      label=r"MH from $q_w$", zorder=4)
            greedy_line, = zoom.plot(panel["kl_g"], panel["g_g"], color=greedy_color, marker="^",
                                     markersize=triangle, markerfacecolor=greedy_color,
                                     label="MH from greedy decode", zorder=3)
            zoom.plot(panel["kl_s"][0], panel["g_s"][0], label=r"local decoder $q_w$", zorder=5, **cross)
            zoom.plot(*target, label=r"target $\widehat p_w$", zorder=6, **star)
            zoom.set_xlim(x0, x1)
            zoom.set_ylim(y0, y1)
            zoom.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
            zoom.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
            zoom.set_xlabel(r"$\mathrm{KL}(\mu\|\pi_{\mathrm{ref}})$ (nats)", labelpad=3)
            # A greedy marker must sit wholly inside or wholly outside the enlarged panel.
            reach = 0.5 * triangle * fig.dpi / 72 + 1.0
            frame = zoom.bbox
            for index, (px, py) in enumerate(zoom.transData.transform(greedy_line.get_xydata())):
                margin = min(px - frame.x0, frame.x1 - px, py - frame.y0, frame.y1 - py)
                if abs(margin) < reach or (margin > 0) != bool(enlarged[index]):
                    cut_markers.append((float(alpha), index))
        if cut_markers:
            raise RuntimeError(f"toy-frontier: markers cut by the enlarged panels: {cut_markers}")
        for ax in axes[:, 0]:
            ax.set_ylabel("Reward gain (nats)", labelpad=3)
        handles, labels = axes[1, 0].get_legend_handles_labels()
        order = [labels.index(name) for name in (r"target $\widehat p_w$", r"local decoder $q_w$",
                                                 r"MH from $q_w$", "MH from greedy decode")]
        fig.legend([Line2D([], [], color=fb.GUIDE, linewidth=1.0)] + [handles[i] for i in order],
                   ["optimal trade-off"] + [labels[i] for i in order], loc="lower center", ncol=5,
                   bbox_to_anchor=(0.5, 0.0), borderaxespad=0, borderpad=0, columnspacing=1.1,
                   handlelength=1.5, handletextpad=0.4)
        save(fig, "toy-frontier")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    style()
    method_overview()
    build_finite_budget(DATA, FIGURES)
    greedy()
    frontier()
    build_recorded_pool(DATA, FIGURES)


if __name__ == "__main__":
    main()
