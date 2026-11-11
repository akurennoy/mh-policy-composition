# MATH transfer study (Appendix G.3)

This directory holds the frozen design of the MATH comparison of MH and SIR.
The study has two cohorts of 100 problems each, drawn from the MATH training
split in a hash order fixed before any generation:

- **Screen** (`data/q1-math/screen.jsonl`): the initial study. Its exploratory
  analyses chose the weighted accuracy and brevity score and the primary
  setting.
- **Replication** (`data/q1-math/replication.jsonl`): the reserved problems.
  The endpoint in `REPLICATION-PREREGISTRATION.md` was recorded before these
  problems were generated.

`PILOT-MANIFEST-v2.json` freezes the policies, prompt template, grader, pool
construction, bootstrap and decision rule. `V2-FORCED-READOUT.md` describes
the forced boxed read-off that follows each sampled response. Version 1 of
the design (`PILOT-MANIFEST.json`, `math-transfer-q1*.json` without `-v2`)
failed its answer-format feasibility gate and generated no screen problem. It
is kept because version 2 refers to it. The manifests are distributed without
source-control identifiers, so the manifest hashes recorded in the provenance
files refer to the original copies.

## Replay without model inference

Each analysis is recomputed from the per-response log weights, correctness
labels and lengths in the compact caches, then compared with the archived
output:

```sh
python reproduce.py run math-screen-analysis
python reproduce.py run math-exploratory
python reproduce.py run math-replication-analysis
python reproduce.py run math-replication-cache
```

| Job | Recomputes | Archived output |
|---|---|---|
| `math-screen-analysis` | Accuracy, length, mixed-pool and selection statistics for every weight and budget on the screen cohort | `paper-decoding/review-experiment-design/math-transfer-q1-v2/summary.json` |
| `math-exploratory` | The post hoc screen analyses, including the weighted score in all 12 settings | `paper-decoding/review-experiment-design/math-transfer-q1-v2-exploratory/results.json` |
| `math-replication-analysis` | The same statistics on the reserved cohort, including the accuracy columns of the Appendix G.3 table | `paper-decoding/review-experiment-design/math-transfer-q1-v2-replication/summary.json` |
| `math-replication-cache` | The prespecified endpoints, including the weighted-score columns of the table | `.../math-transfer-q1-v2-replication/preregistered.json` |

## Regenerating responses

Generation needs a GPU, the base model and the two specialist adapters listed
in `external-artifacts.json`, and the GPU dependency lock. The raw response
records are not distributed.

```sh
python scripts/q1_math/prepare.py            # rebuilds and verifies the cohorts from the pinned dataset revision
python scripts/q1_math/manifest.py --version 2 --check
python scripts/certificates/run.py --config experiments/q1-math/math-transfer-q1-v2-feasibility.json --gpus N
python scripts/certificates/run.py --config experiments/q1-math/math-transfer-q1-v2.json --gpus N
python scripts/certificates/run.py --config experiments/q1-math/math-transfer-q1-v2-replication.json --gpus N
```

`run.py` launches `scripts/q1_math/generate.py` for each weight and then the
analysis named in the configuration: `scripts/q1_math/feasibility.py` for the
feasibility cohort and the frozen `paper-decoding/scripts/q1_math_analysis.py`
or `q1_math_replication_analysis.py` for the other two. The distributed
version 2 configurations already carry the response cap and batch size that
the feasibility run selected.

The manifest check reports `scripts/certificates/run.py` as changed. This
release replaces its source-control lookup with a fixed label and changes
nothing else. Because of that one difference, run the feasibility analysis
with `python scripts/q1_math/feasibility.py --config
experiments/q1-math/math-transfer-q1-v2-feasibility.json --allow-drift` if the
launcher's own call stops on the drift check.

Sampling is seeded, but regenerated responses can differ across hardware and
library versions, so compare regenerated statistics with the archived
intervals, not digit by digit.
