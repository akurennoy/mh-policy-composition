"""Shared typography and PDF checks for the manuscript's LLM figure."""

import re
import subprocess
from matplotlib import font_manager
from matplotlib.ticker import NullLocator

INK, GRAY = "#1A1A1A", "#4D4D4D"
WEIGHT_COLORS = {0.25: "#059488", 0.5: "#724aab", 0.75: "#dd6f23"}
SIR_DASH = (0, (3.0, 1.5))
DOT = (0, (1.2, 1.2))


def run(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True).stdout


def text_font():
    for family in ("Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            continue
    raise RuntimeError(
        "A Times-family font is required; no sans-serif substitution is allowed."
    )


def style():
    return {
        "font.family": "serif",
        "font.serif": [text_font()],
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.3,
        "lines.markeredgewidth": 0.7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.labelspacing": 0.12,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.4,
        "path.simplify": False,
    }


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(colors=GRAY, labelcolor=INK, pad=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#E3E6E9", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def pdf_checks(path):
    fonts = run("pdffonts", str(path))
    assert "Type 3" not in fonts and "DejaVuSans" not in fonts and ("STIX" not in fonts)
    rows = [line for line in fonts.splitlines()[2:] if line.strip()]
    assert rows and all(
        (re.search("\\s+yes\\s+yes\\s+yes\\s+\\d+\\s+\\d+\\s*$", row) for row in rows)
    )
    images = run("pdfimages", "-list", str(path))
    assert not any(
        (re.match("\\s*\\d+\\s+\\d+\\s+", line) for line in images.splitlines()[2:])
    )
    return {
        "pdffonts": fonts,
        "pdfimages": images,
        "pdfinfo": run("pdfinfo", str(path)),
    }
