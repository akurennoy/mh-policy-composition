# Rebuilding the manuscript figures

The seven figure PDFs referenced by `main.tex` are checked in. Compiling the
paper does not require rerunning experiments or regenerating figures.

The plotting scripts use the saved results and frozen inputs below. They run
on CPU and require NumPy, Matplotlib, Pillow, a Times-family font, and Poppler.
Figure 1 also requires Tectonic. Run the commands from `paper-decoding/`.

| Figure PDF | Source and inputs | Rebuild command |
|---|---|---|
| `method-overview.pdf` | Exact four-response example, `build_running_example.py`, and `method-overview.tex` | `python scripts/build_figures.py` |
| `finite-budget-results.pdf` | Frozen finite-budget means and nearby-policy curves in `figures/data/` | `python scripts/plot_finite_budget.py` |
| `llm-results.pdf` | Archived certificate and task summaries under `../results/` | `python scripts/plot_llm_results.py` |
| `rebuttal-length-budget.pdf` | The exact length/disagreement grid and `../results/rebuttal/spread-regimes.json` | `python scripts/plot_length_budget.py` |
| `greedy-initialization.pdf` | Frozen `greedy_init_kl.csv` and `theorem1_kl_vs_M_mean.csv` | `python scripts/build_figures.py` |
| `toy-frontier.pdf` | Frozen `toy-frontier.npz` | `python scripts/build_figures.py` |
| `llm-tree-kl.pdf` | `../results/llm-tree/summary.json` | `python scripts/plot_llm_tree.py` |

`build_figures.py` also redraws the archived recorded-pool diagnostic from
`conv-t4.npz` and `conv-hh.npz`. It does not regenerate model responses.
Plot builders write PDFs, PNG previews, and numerical or layout checks.
The manuscript uses the PDFs. Include Figure 1 at `0.90\textwidth` and
Figures 2 and 3 at the widths specified in `main.tex` to preserve label sizes.

The length-grid input is
`rebuttal-revision-2026-11-07/results/exact-length-check.json`.
It is retained as a frozen scientific input. The earlier plans and response
drafts in that directory are not needed to reproduce the figure.

Run the available figure checks after regeneration:

```sh
python scripts/verify_finite_budget.py
python scripts/test_llm_results_figure.py
python scripts/test_length_budget_figure.py
python scripts/test_llm_tree_figure.py
```

The finite-budget check compares plotted values with the frozen inputs.
The LLM, length-grid, and continuation-tree checks rebuild in temporary
directories and check numerical values and plotting geometry.
