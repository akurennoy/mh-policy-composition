# Policy-composition manuscript

The current manuscript is `main.tex`, with its compiled PDF in `main.pdf`.
All manuscript text and appendices are inline. The bibliography, styles and
7 referenced figure PDFs are separate. The revised paper has ten main-text
pages and 60 pages in total.

## Build

From this directory:

```sh
tectonic --keep-logs main.tex
python3 ../scripts/check_tex.py main.tex
```

The source also supports the standard LaTeX/BibTeX build. Generated TeX logs
and auxiliary files are not part of the manuscript release.

## Rebuttal comments and experiments

[Final rebuttal comments](rebuttal-final/REBUTTAL-COMMENTS.md)
contain the manuscript revision summary and the individual reviewer replies. L1s6 has 2 replies, covering W1/Q1/W2 and Q2/Q3. The
[final response folder](rebuttal-final/README.md) has individual Markdown and
plain-text copies, with titles and character counts in `comment-manifest.json`.
The dated revision folders retain the earlier working drafts.

[Additional comparison experiments](../experiments/rebuttal/README.md)
documents the CPU reproduction code and saved results behind Corollary 1,
Table 1, the controls in Appendix C, Appendix G and the author responses.
From the project root:

```sh
python scripts/rebuttal_analysis.py all --check
python scripts/rebuttal_followup.py all --check
```

## Updated figures

Figure 1 uses the exact four-response example. Regenerate its data with
`python scripts/build_running_example.py`, then compile
`figures/method-overview.tex` from the `figures/` directory. Figure 3 is built
from the archived task and certificate summaries:

```sh
python scripts/plot_llm_results.py
```

The plotting script needs NumPy, Matplotlib, Pillow, a Times-family font and
Poppler utilities. It checks that observations and uncertainty intervals are
not clipped. The distributed PDF can be built without rerunning the plots.

The appendix figure for the length and disagreement study,
`figures/rebuttal-length-budget.pdf`, is built by
`scripts/plot_length_budget.py` from the exact grid results.
`figures/BUILD.md` describes every figure, its inputs and its checks.
Run `python reproduce.py run length-grid-figure-check` from the companion root
to check its exact plotted values and layout.

Appendix G.3's reserved MATH endpoint can be replayed from the included
analysis cache without model inference:

```sh
python paper-decoding/scripts/q1_math_replication_analysis.py \
  --cache paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/analysis-cache.npz \
  --out results/rebuttal/math-replication-replay
```

This recomputes the endpoint analysis. It does not regenerate the MATH responses.

## Anonymous code release

The reviewed export is controlled by `../companion/manuscript-catalog.json`.
From the project root, use a new output directory:

```sh
python scripts/export_manuscript_companion.py \
  --out paper-decoding/companion-release/revised \
  --archive paper-decoding/companion-release/revised.zip
```

The export includes the manuscript and the selected reproducible analyses.
Rebuttal comments and internal working notes are not part of that export.
