"""Export a frozen, preliminary GSM8K report and publication figure."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gsm8k-draft-update-20260918'
OUT.mkdir(parents=True, exist_ok=True)
sources = {
    'specialists.json': ROOT / 'results/llm-regularised-selected-validation1024/summary.json',
    'pilot.json': ROOT / 'results/llm-regularised-continuous1024-pilot/fit-256/summary.json',
    'pilot-curve.csv': ROOT / 'results/llm-regularised-continuous1024-pilot/fit-256/curve.csv',
    'certificate.json': ROOT / 'results/llm-regularised-continuous1024-pilot/fit-256/certificate.json',
}
manifest = {}
for name, source in sources.items():
    shutil.copyfile(source, OUT / name)
    manifest[name] = dict(source=str(source.relative_to(ROOT)),
                          sha256=hashlib.sha256(source.read_bytes()).hexdigest())
(OUT / 'sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
specialists = json.loads((OUT / 'specialists.json').read_text())
pilot = json.loads((OUT / 'pilot.json').read_text())
certificate = json.loads((OUT / 'certificate.json').read_text())
with (OUT / 'pilot-curve.csv').open() as handle:
    rows = list(csv.DictReader(handle))

os.environ.setdefault('MPLCONFIGDIR', '/tmp/regularised-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
blue, orange, green = '#0072B2', '#D55E00', '#009E73'
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.65), layout='constrained')
ax = axes[0]
for policy, label, color, marker, offset in [
        ('accuracy', 'Accuracy specialist', blue, 'o', (-10, 12)),
        ('continuous', 'Brevity specialist', orange, 's', (10, -25))]:
    m = next(m for m in specialists['metrics'] if m['policy'] == policy)
    ax.scatter(m['mean_tokens'], 100*m['accuracy'], c=color, marker=marker, s=60, zorder=3)
    ax.annotate(label, (m['mean_tokens'], 100*m['accuracy']), xytext=offset,
                textcoords='offset points', ha='right' if policy == 'accuracy' else 'left', color=color)
ax.text(.05, .93, '35.8% fewer tokens\n1.45 pp accuracy cost', transform=ax.transAxes,
        va='top', fontsize=9)
ax.set(xlim=(215, 430), ylim=(84.5, 88.1), xlabel='Mean generated tokens', ylabel='Accuracy (%)')
ax.set_title('(a) Specialists · 1,000 problems', loc='left', fontsize=10, pad=12)

n = np.array([int(r['iteration']) for r in rows])
def values(key):
    return np.array([float(r[key]) for r in rows])
for ax, key, lo, hi, color, title, ylabel in [
    (axes[1], 'improvement', 'lower', 'upper', blue,
     '(b) MH objective · 16 problems', r'Objective improvement $\Delta J/\beta$ (nats)'),
    (axes[2], 'length_paired_difference', 'length_difference_lower', 'length_difference_upper', green,
     '(c) MH length · 16 problems', 'Mean token change from proposal q')]:
    ax.axhline(0, color='.55', linewidth=.8)
    ax.fill_between(n, values(lo), values(hi), color=color, alpha=.17, linewidth=0)
    ax.plot(n, values(key), 'o-', color=color, linewidth=1.6, markersize=4,
            label='Estimated improvement')
    ax.axvline(8, color='.55', linestyle=':', linewidth=1)
    ax.set(xlabel='MH proposals n', ylabel=ylabel, xticks=[0, 4, 8, 12, 16], xlim=(-.5, 16.5))
    ax.set_title(title, loc='left', fontsize=10, pad=12)
    ax.text(.96, .96 if key == 'improvement' else .10, 'n = 8 primary',
            transform=ax.transAxes, ha='right', va='top', fontsize=8, color='.35')
cr=certificate['rows']
axes[1].plot([r['iteration'] for r in cr], [r['mean'] for r in cr], '--', color=orange,
             label='Certificate: empirical mean')
axes[1].plot([r['iteration'] for r in cr], [r['lower'] for r in cr], ':', color='#333333',
             label='95% lower bound (fixed prompts)')
axes[1].legend(loc='lower right', fontsize=6.5, frameon=True, framealpha=.95)
for ax in axes:
    ax.grid(axis='y', color='.92', linewidth=.6)
    ax.set_axisbelow(True)
fig.get_layout_engine().set(w_pad=.04, h_pad=.04, wspace=.08)
for ext in ['pdf', 'svg', 'png']:
    fig.savefig(OUT / f'gsm8k-preliminary-results.{ext}', dpi=300, facecolor='white')
plt.close(fig)

caption = '''Preliminary GSM8K validation results with a 1,024-token generation cap.
(a) Accuracy and continuous-brevity specialists evaluated on the same 1,000
validation problems, with four responses per problem. Points are descriptive
means; paired uncertainty is reported in the text. (b–c) Independent-proposal
Metropolis–Hastings (MH) at equal specialist weights on 16 validation problems:
estimated implicit regularised objective improvement and paired token-length
change relative to the initial proposal q. Four replications use 256 independent
fitting samples and 32 evaluation blocks per problem, each with one initial
state and 16 fresh proposals. Shading gives pointwise 95% hierarchical bootstrap
intervals (200 draws), refitting the scalar density ratio in every draw; it does
not capture fitting approximation bias. The designated endpoint is n=8; other
iterations are exploratory. Panels use different prompt sets and decoding
settings and should not be compared as a shared accuracy frontier. The
fitting-size sensitivity study is ongoing; no official-test results are shown.
In (b), the dashed curve estimates the Section 5.3 certificate E[G_(n+1)],
where G_M = log(mean(rho)) - mean(log(rho)), from the original independent
proposal groups (not retained chain states). The dotted curve is its clipped
Hoeffding lower confidence bound, using cap B=10 nats and familywise alpha=0.05
over n=1,...,16, with 2,048 independent groups at each budget. This simultaneous
bound is conditional on the 16 fixed prompts and selected checkpoints; unlike
the blue bootstrap band, it does not cover population-prompt sampling. Empirical
certificate means alone are not confidence guarantees. All objective curves
are normalized by beta, in nats; multiply by beta for unnormalized J units.'''
(OUT / 'figure-caption.txt').write_text(caption + '\n')
report = '''# Preliminary GSM8K results for the draft

Snapshot: 18 September 2026. Completed results only; the fitting-size extension
is still running. All generation uses a 1,024-token cap. No official GSM8K test
data has been used.

## Specialist trade-off

Gemma-4-E2B-it accuracy and continuous-brevity adapters were trained using DPO
from the same 4,000-problem candidate pool (four candidates per problem).
Continuous brevity ranks responses by −L/1024. DPO uses this ordering, not the
numeric reward magnitudes. Held-out evaluation uses 1,000 problems and four
responses per specialist:

| Specialist | Accuracy | Mean tokens | Responses below 256 tokens | Hits 1,024 cap |
|---|---:|---:|---:|---:|
| Accuracy | 86.875% | 390.77 | 26.35% | 134/4,000 (3.35%) |
| Continuous brevity | 85.425% | 250.95 | 64.125% | 14/4,000 (0.35%) |

Continuous brevity saves **139.82 tokens (35.8%)** for an accuracy cost of
**1.45 percentage points**. Paired 95% prompt-bootstrap intervals are
[132.68, 146.88] tokens saved and [0.325, 2.65] accuracy points lost (2,000
bootstrap draws). Both specialists have zero empty responses. This is a useful,
modest trade-off supporting continuation of the exploratory experiment.
The evaluation was expanded after the initial 128-problem comparison; the
additional 872 problems have the same directional accuracy effect, but their
interval includes zero (−1.20 points, interval [−2.38, +0.06]). Thus the combined
result is not independent confirmatory evidence.

Earlier matched screening on 128 problems found that the binary-256 specialist
shortened responses by 112.4 tokens, without a resolved accuracy difference
(−0.59 points, interval [−4.10, +2.93]). Binary-128 had no resolved length effect
and only 75 informative training pairs. Pair counts and optimizer updates differ
across rewards, so these results do not isolate reward shape at matched compute.

## Initial MH pilot

Probability-identity, endpoint and independent teacher-forcing controls passed.
The equal-weight pilot uses 16 validation problems, four replications, 256
independent fitting samples per problem/replication, and 32 evaluation blocks
with one initial proposal plus 16 fresh proposals. Total measurement cost is
51,200 rollouts. Model inference is FP32 with full-vocabulary sampling and FP64
probability accumulation. Standalone specialist evaluation instead uses BF16,
top-p 0.95 and top-k 64; its aggregate accuracy is not directly comparable with
this smaller pilot.

At the designated **eight-proposal endpoint** (nine deployed rollouts):

| Quantity | Estimate | Pointwise 95% interval |
|---|---:|---:|
| Implicit objective improvement over q | +2.188 nats | [+1.643, +2.880] |
| Mean token change from q | −29.81 | [−46.80, −16.77] |
| Accuracy change from q | −0.195 percentage points | [−0.879, +0.540] |

Mean response length falls from 338.56 to 308.75 tokens; accuracy is 95.02% at
q and 94.82% after eight proposals. Acceptance over the first eight proposals
is 39.55%. None of the 2,048 retained endpoint responses hits the cap, versus
4/2,048 (0.195%) initial responses. The accuracy interval includes zero; this
does not establish accuracy equivalence. The primary endpoint is the implicit
regularised objective of the supplied checkpoints, not external accuracy or
the numeric training reward. Intervals use 200 hierarchical bootstrap draws
with ratio refitting, and exclude fitting approximation bias.

## Remaining work

The objective CI half-width is 0.618 nats, above the provisional 0.025-nat
precision target. Nested fitting pools of 512, 1,024 and 2,048 are being generated
while preserving the existing evaluation chains. This will assess fitting-size
sensitivity; it cannot by itself resolve uncertainty across problems. The
confirmatory sample size and compute budget must be assessed after that check.
The current results support a preliminary positive objective-improvement claim,
not a completed precision-qualified or official-test claim.

## Suggested draft paragraph

On 1,000 held-out GSM8K validation problems, continuous-brevity specialization
reduced mean response length from 390.8 to 250.9 tokens (35.8%) at an accuracy
cost of 1.45 percentage points (86.875% versus 85.425%); cap-hit rates were 3.35%
and 0.35%, respectively. In a separate 16-problem validation pilot, eight
independent-proposal MH steps improved the estimated implicit regularised
objective by 2.19 nats (pointwise 95% bootstrap interval 1.64–2.88), while
reducing mean length by 29.8 tokens with no statistically resolved accuracy
change. These preliminary results use a 1,024-token cap throughout. Fitting-size
sensitivity and confirmatory precision remain under evaluation.

## Figure and reproducibility

Use `gsm8k-preliminary-results.pdf` for the draft; SVG and 300-dpi PNG versions
are also supplied. `figure-caption.txt` contains the full caption. Frozen source
JSON/CSV files and SHA-256 hashes are included in this directory. Reproduce with
`python3.12 scripts/llm_regularised_draft_update.py`.
The script reads only completed specialist and fit-256 results; it does not
alter or interrupt the running experiment.
'''
cert8=certificate['rows'][8]
report += f'''
## Section 5.3 certificate overlay

The manuscript was updated to commit 66d4e01. At each MH budget n, the
certificate bounds cumulative improvement relative to q, not the incremental
gain from step n−1 to n. Using M=n+1 independent proposal weights, we compute
G_M = log(mean(rho)) − mean(log(rho)) in stable log space.

At n=8 the empirical certificate mean is **{cert8['mean']:.3f} nats**, versus
the density-ratio objective estimate **2.188 nats**. The simultaneous 95%
confidence lower bound is **{cert8['lower']:.3f} nats**, conditional on the
16 fixed prompts and checkpoints. It uses 2,048 independent groups, clipping
cap B=10 nats, and a union bound over all 16 nonzero budgets. The cap and alpha
were fixed before certificate computation, without searching over observed
gaps; this remains a retrospective exploratory analysis. The clipped fraction
at n=8 is {cert8['clipped_fraction']:.2%}. No new generation is required.

The empirical mean is not itself a finite-sample guarantee. The Hoeffding
bound controls rollout uncertainty for these fixed prompts, whereas the blue
bootstrap band also resamples prompts. The bound therefore does not certify
the same population estimand covered by that band. Units throughout the
objective panel are normalized improvement Delta J / beta; for the DPO
coefficient beta=0.1, multiply these values by 0.1 to express the chosen
implicit objective in unnormalized units. This does not assert exact
optimization of the original numeric training rewards.

`certificate.json` records all budgets, clipping diagnostics, confidence
parameters and the scope of the guarantee. Future pilot analyses automatically
compute and plot the same certificate alongside their objective estimates.
'''
(OUT / 'REPORT.md').write_text(report)
print(OUT)
