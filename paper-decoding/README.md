# Manuscript analyses and figures

This directory holds the analysis code, frozen inputs and figure builders
behind the manuscript's displays. The manuscript PDF and LaTeX source are not
distributed here.

| Path | Contents |
|---|---|
| `enumerable-follow-up/` | Matched-compute comparison code and saved results |
| `scripts/` | Figure builders, figure checks and the MATH analyses |
| `figures/` | Reference figure PDFs, their frozen inputs and `BUILD.md` |
| `generated/` | LaTeX table fragments for the output-evaluation and continuation-tree results |
| `review-experiment-design/` | MATH analysis caches and archived outputs (Appendix G.3) |
| `rebuttal-revision-2026-11-07/results/` | Exact length/disagreement grid used by the Appendix C.2 figure |

## Additional comparison experiments

[Additional comparison experiments](../experiments/rebuttal/README.md)
documents the CPU reproduction code and saved results behind Corollary 1,
Table 1, the controls in Appendix C and Appendix G. From the project root:

```sh
python scripts/rebuttal_analysis.py all --check
python scripts/rebuttal_followup.py all --check
```

## Figures

`figures/BUILD.md` describes every figure, its inputs and its checks. The
plotting scripts need NumPy, Matplotlib, Pillow, a Times-family font and
Poppler utilities; Figure 1 also needs Tectonic. From this directory:

```sh
python scripts/build_figures.py
python scripts/plot_llm_results.py
python scripts/plot_length_budget.py
```

Run `python reproduce.py run length-grid-figure-check` from the project root
to check the length/disagreement figure's plotted values and layout.

## MATH endpoint replay

Appendix G.3's reserved MATH endpoint can be replayed from the included
analysis cache without model inference. From the project root:

```sh
python paper-decoding/scripts/q1_math_replication_analysis.py \
  --cache paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/analysis-cache.npz \
  --out results/rebuttal/math-replication-replay
```

This recomputes the endpoint analysis. It does not regenerate the MATH responses.
