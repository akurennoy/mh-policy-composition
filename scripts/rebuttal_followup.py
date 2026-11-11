"""Reproduce the merged rebuttal's timing, fixed-variance and weight-spread results.

The alignment job checks and summarizes archived GSM8K aggregate statistics.
Recomputing those aggregates from raw responses uses review_task_alignment.py.
Every job runs sequentially on one numerical thread, without model inference.
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.llm_tree import kl, mh_laws, sir_laws
from harness.module_chain import build_module_problem, level_log_q, level_log_target, level_log_w
from scripts.exp55_matched_compute import draw_smc
from scripts.rebuttal_analysis import checked_cache, compare, priority_probabilities

RESULTS = ROOT / "results/rebuttal"


def alignment_summary():
    """Summarize the audited raw-response analysis without inferring pool labels."""
    path = RESULTS / "gsm8k-alignment.csv"
    rows = []
    with path.open() as stream:
        for record in csv.DictReader(stream):
            counts = {kind: int(record[f"pools_{kind}"]) for kind in ("all_correct", "mixed", "all_incorrect")}
            pools = int(record["pools"])
            assert sum(counts.values()) == pools
            total = float(record["selection_tv_mean"]) * pools
            by_class = {
                kind: counts[kind] * float(record[f"selection_tv_mean_{kind}"])
                for kind in counts
            }
            assert math.isclose(sum(by_class.values()), total, rel_tol=1e-12)
            mixed_share = by_class["mixed"] / total
            assert math.isclose(mixed_share, float(record["mixed_selection_tv_share"]), rel_tol=1e-12)
            rows.append(dict(
                weight=float(record["weight"]), M=int(record["M"]), pools=pools,
                pure_pool_share_of_selection_tv=1-mixed_share,
                mixed_pools=counts["mixed"], mixed_fraction=counts["mixed"]/pools,
                mean_conditional_selection_tv=total/pools,
            ))
    assert len(rows) == 15
    shares = [r["pure_pool_share_of_selection_tv"] for r in rows]
    pure = [1-r["mixed_fraction"] for r in rows]
    return dict(
        scope="Descriptive summary of audited candidate-pool statistics. Conditional selection TV is not marginal TV or a population task-gain confidence bound.",
        input_text_sha256=hashlib.sha256(path.read_text().encode()).hexdigest(),
        raw_analysis_driver="paper-decoding/scripts/review_task_alignment.py",
        rows=rows, pure_pool_share_range=[min(shares), max(shares)],
        pure_pool_fraction_range=[min(pure), max(pure)],
    )


def variance_control():
    """Check every integer budget, with log-weight variance held fixed."""
    c = 4 * math.log(0.6)**2
    budgets = list(range(1, 33))
    rows = []
    for n in (16, 32, 64, 128, 256):
        a, b = 0.5, math.exp(-2*math.sqrt(c/n))
        lq, lw, lp = level_log_q(n, a), level_log_w(n, b), level_log_target(n, a, b)
        q = np.exp(lq)
        q /= q.sum()
        lp -= np.logaddexp.reduce(lp)
        mh, _ = mh_laws(q, lw, budgets)
        sir, _ = sir_laws(q, lw, budgets)
        curves = [dict(M=m, mh_kl=kl(mh[m], lp), sir_kl=kl(sir[m], lp)) for m in budgets]
        for row in curves:
            assert row["mh_kl"] <= row["sir_kl"] + 1e-12
        minimum = {
            method: next(r["M"] for r in curves if r[f"{method}_kl"] <= 0.01)
            for method in ("mh", "sir")
        }
        rows.append(dict(
            modules=n, response_length=2*n, a=a, b=b,
            log_weight_variance=n*a*(1-a)*math.log(b)**2,
            mh_minimum_budget=minimum["mh"], sir_minimum_budget=minimum["sir"], curves=curves,
        ))
    return dict(
        scope="Exact structured module distributions. The proposal log-weight variance is fixed while length grows. The target may vary in this control.",
        variance=c, kl_tolerance=0.01, all_integer_budgets=budgets, rows=rows,
    )


def timing_control():
    """Replay the reported timing example with the production seeds and chunks."""
    n, a, b, m = 7, 0.5, 0.3, 9
    chunk, samples, batches = 10000, 100000, 8
    lq, lw, lp = level_log_q(n, a), level_log_w(n, b), level_log_target(n, a, b)
    q = np.exp(lq)
    q /= q.sum()
    p = np.exp(lp)
    mh = mh_laws(q, lw, [m])[0][m]
    sir = sir_laws(q, lw, [m])[0][m]
    exact = dict(mh_tv=float(np.abs(mh-p).sum()/2), sir_tv=float(np.abs(sir-p).sum()/2))
    rows = []
    # These indices identify the two cells and methods in the original timing grid.
    for order, instance_index in (("early", 20), ("delayed", 21)):
        problem = build_module_problem(n, a, b, order)
        target = np.bincount(problem["branch_cell"], weights=problem["pstar"], minlength=2**n)
        target /= target.sum()
        tv_batches, target_batches = [], []
        for method_index, values in ((5, tv_batches), (8, target_batches)):
            for batch in range(batches):
                rng = np.random.default_rng([20261106, instance_index, m, method_index, batch])
                counts = np.zeros(2**n, dtype=np.int64)
                for _ in range(samples//chunk):
                    if method_index == 5:
                        ids = draw_smc(problem, chunk, m, rng, adaptive=True)
                    else:
                        ids = np.searchsorted(problem["target_cdf"], rng.random(chunk)).clip(0, problem["S"]-1)
                    counts += np.bincount(problem["branch_cell"][ids], minlength=2**n)
                values.append(float(np.abs(counts/samples-target).sum()/2))
        rows.append(dict(
            order=order, smc_tv_mean=float(np.mean(tv_batches)),
            smc_tv_sd=float(np.std(tv_batches, ddof=1)), smc_batch_tv=tv_batches,
            direct_target_tv_mean=float(np.mean(target_batches)), direct_target_batch_tv=target_batches,
        ))
    return dict(
        scope="TV over complete branch configurations equals full-response TV because labels are uniform and do not affect decisions. SMC estimates have sampling bias. Exact-target draws show its scale.",
        modules=n, a=a, b=b, response_length=2*n, candidates_or_particles=m,
        conditional_policy_evaluations=2*n*m, batches=batches, samples_per_batch=samples, chunk=chunk,
        seed=20261106, resampling="Multinomial when ESS < particle count/2 at nonterminal steps.",
        exact=exact, rows=rows,
    )


def budget_profile(n, a, b, budgets, tolerances):
    lq, lw, lp = level_log_q(n, a), level_log_w(n, b), level_log_target(n, a, b)
    q = np.exp(lq)
    q /= q.sum()
    p = np.exp(lp-np.logaddexp.reduce(lp))
    mh, _ = mh_laws(q, lw, budgets)
    sir, _ = sir_laws(q, lw, budgets, tolerance=1e-13)
    tv = dict(
        mh=[float(np.abs(mh[m]-p).sum()/2) for m in budgets],
        sir=[float(np.abs(sir[m]-p).sum()/2) for m in budgets],
        # No rule returning one of m iid candidates can put more than m*q on a response.
        any_selector=[float(np.clip(p-m*q, 0, None).sum()) for m in budgets],
    )
    for h, s, floor in zip(tv["mh"], tv["sir"], tv["any_selector"]):
        assert floor <= h + 1e-12 and h <= s + 1e-12
    nine = budgets.index(9)
    return dict(
        modules=n, response_length=2*n, a=a, b=b,
        log_weight_sd=math.sqrt(n*a*(1-a))*abs(math.log(b)),
        mh_tv_at_M9=tv["mh"][nine], sir_tv_at_M9=tv["sir"][nine],
        selector_tv_floor_at_M9=tv["any_selector"][nine],
        minimum_budgets={
            str(tol): {
                name: next((m for m, value in zip(budgets, values) if value <= tol), None)
                for name, values in tv.items()
            }
            for tol in tolerances
        },
    )


def task_spread(task):
    path, checksum = checked_cache(ROOT/"results/certificates"/task, "certificate-cache.npz", "cache-provenance.json")
    with np.load(path, allow_pickle=False) as saved:
        logs, weights = saved["log_rho"], saved["weights"]
    sd = logs.reshape(len(weights), logs.shape[1], -1).std(axis=-1, ddof=1)
    return dict(
        task=task, cache_sha256=checksum, prompts=int(logs.shape[1]),
        draws_per_prompt=int(logs.shape[2]*logs.shape[3]),
        rows=[
            dict(
                weight=float(w), median_log_weight_sd=float(np.median(sd[i])),
                quartiles=np.quantile(sd[i], [0.25, 0.75]).tolist(),
                fraction_below_1=float((sd[i] < 1).mean()),
                fraction_above_1_5=float((sd[i] > 1.5).mean()),
            )
            for i, w in enumerate(weights)
        ],
    )


def spread_regimes():
    """Relate the proposal spread of log weight to budgets and coverage floors."""
    budgets = list(range(1, 130))
    tolerances = (0.05, 0.02, 0.01, 0.005)
    grid = []
    for n, delta in itertools.product([1, 4, 16, 64, 256], [0.5, 1.0, 1.5]):
        b = 1/math.cosh(delta)
        grid.append(dict(delta=delta, **budget_profile(n, b/(1+b), b, budgets, tolerances)))
    saved = {
        (r["length"], r["delta"]): r
        for r in json.loads((RESULTS/"equal-error-budgets.json").read_text())["rows"]
    }
    for row in grid:
        reference, found = saved[row["response_length"], row["delta"]], row["minimum_budgets"]["0.01"]
        assert found["mh"] == reference["minimum_tested_mh_budget"]
        assert found["sir"] == reference["minimum_tested_sir_budget"]
    ordered = sorted(grid, key=lambda r: r["log_weight_sd"])
    for earlier, later in zip(ordered, ordered[1:]):
        assert earlier["mh_tv_at_M9"] <= later["mh_tv_at_M9"]
    ratios = [
        r["minimum_budgets"]["0.01"]["sir"]/r["minimum_budgets"]["0.01"]["mh"]
        for r in grid if r["minimum_budgets"]["0.01"]["sir"] is not None
    ]
    c = 4*math.log(0.6)**2
    control = [
        budget_profile(n, 0.5, math.exp(-2*math.sqrt(c/n)), budgets, tolerances)
        for n in (16, 32, 64, 128, 256)
    ]
    return dict(
        scope="Exact structured module distributions. The spread is the proposal standard deviation of log weight. The any-selector entries are coverage lower bounds on TV, not errors of an implemented method. Task rows summarize recorded weights and do not identify a regime with certainty.",
        tv_tolerances=list(tolerances), all_integer_budgets=[1, 129],
        settings_reaching_tv_0_01=len(ratios), median_sir_to_mh_budget_ratio=float(np.median(ratios)),
        grid=grid, fixed_variance=control,
        tasks=[task_spread(task) for task in ("gsm8k", "hh-rlhf-gpt2")],
    )


def reward_tilt():
    """Apply both selection rules to a reward-tilted target on recorded HH-RLHF candidates."""
    path, checksum = checked_cache(
        ROOT/"results/output-evaluation/hh-rlhf-gpt2", "replay-cache.npz", "provenance.json")
    with np.load(path, allow_pickle=False) as saved:
        g, metrics, methods = saved["group_metrics"], list(saved["metrics"]), list(saved["methods"])
        budgets, weights = list(saved["budgets"]), saved["weights"]
    first = g[:, :, :, budgets.index(1), methods.index("q"), :]
    rewards = first[..., metrics.index("weighted_reward")]
    product_logs = first[..., metrics.index("selected_log_rho")]
    n = rewards.shape[1]
    rng = np.random.default_rng(20261107)
    boot = np.array([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(1000)], dtype=float)/n

    def expected_rewards(log_weights, r):
        mh = priority_probabilities(log_weights)
        sir = np.exp(log_weights-log_weights.max(axis=-1, keepdims=True))
        sir /= sir.sum(axis=-1, keepdims=True)
        return (mh*r).sum(axis=-1).mean(axis=-1), (sir*r).sum(axis=-1).mean(axis=-1)

    rows, product = [], []
    for wi, w in enumerate(weights):
        local = float(rewards[wi].mean())
        for m in (3, 5, 8):
            subsets = np.array(list(itertools.combinations(range(8), m)))
            r = rewards[wi][:, subsets]
            h, s = expected_rewards(product_logs[wi][:, subsets], r)
            product.append(dict(
                weight=float(w), M=m, mh_minus_sir=float((h-s).mean()),
                interval=np.quantile(boot@(h-s), [0.025, 0.975]).tolist(),
            ))
            for temperature in (0.25, 1.0, 4.0):
                h, s = expected_rewards(r/temperature, r)
                assert (h-s).min() > -1e-12
                rows.append(dict(
                    weight=float(w), temperature=temperature, M=m, local_reward=local,
                    sir_reward=float(s.mean()), mh_reward=float(h.mean()),
                    mh_minus_sir=float((h-s).mean()),
                    interval=np.quantile(boot@(h-s), [0.025, 0.975]).tolist(),
                    mh_gain_over_sir_gain=float((h.mean()-local)/(s.mean()-local)),
                ))
    return dict(
        scope="A different target from the policy product: proportional to q_w exp(R_w/temperature), with R_w the weighted reward-model score. Theorem 1 covers it. The first responses of the eight independent groups form an iid pool, and all subsets and selection randomness are integrated. Higher reward than SIR is expected by construction. Rewards are reward-model proxies. Intervals are pointwise whole-prompt bootstrap intervals.",
        cache_sha256=checksum, prompts=n, candidates_per_prompt=8, rows=rows, product_target=product,
    )


def tex_number(x):
    if x == 0:
        return "0"
    if x >= 1e-3:
        return f"{x:.4f}"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def spread_table(value):
    """Format the appendix rows in increasing order of the proposal spread."""
    lines = []
    for r in sorted(value["grid"], key=lambda r: r["log_weight_sd"]):
        budgets = r["minimum_budgets"]["0.01"]
        cells = [str(r["response_length"]), f"{r['delta']:g}", f"{r['log_weight_sd']:.2f}"]
        cells += [tex_number(r[key]) for key in ("mh_tv_at_M9", "sir_tv_at_M9", "selector_tv_floor_at_M9")]
        cells += [
            str(budgets[name]) if budgets[name] is not None else "$>129$"
            for name in ("mh", "sir", "any_selector")
        ]
        lines.append(" & ".join(cells) + r"\\")
    return "\n".join(lines) + "\n"


def tilt_table(value):
    """Format the temperature-1 rows of the reward-tilt control."""
    lines = []
    for r in value["rows"]:
        if r["temperature"] != 1.0:
            continue
        lower, upper = r["interval"]
        lines.append(" & ".join([
            f"{r['weight']:g}", str(r["M"]),
            *(f"${r[key]:.3f}$" for key in ("local_reward", "sir_reward", "mh_reward")),
            f"${r['mh_minus_sir']:.3f}$ [${lower:.3f}$, ${upper:.3f}$]",
            f"{r['mh_gain_over_sir_gain']:.2f}",
        ]) + r"\\")
    return "\n".join(lines) + "\n"


JOBS = {
    "alignment-summary": alignment_summary, "variance-control": variance_control,
    "timing-control": timing_control, "spread-regimes": spread_regimes,
    "reward-tilt": reward_tilt,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["all", *JOBS], default="all", nargs="?")
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--check", action="store_true", help="Recompute and compare with the saved results.")
    args = parser.parse_args()
    names = list(JOBS) if args.job == "all" else [args.job]
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        value = JOBS[name]()
        path = args.out / f"{name}.json"
        if args.check:
            compare(value, json.loads(path.read_text()))
            if name == "spread-regimes":
                assert (args.out / "spread-table.tex").read_text() == spread_table(value)
            if name == "reward-tilt":
                assert (args.out / "reward-tilt-table.tex").read_text() == tilt_table(value)
            print(f"Verified {name}", flush=True)
        else:
            path.write_text(json.dumps(value, indent=2)+"\n")
            if name == "spread-regimes":
                (args.out / "spread-table.tex").write_text(spread_table(value))
            if name == "reward-tilt":
                (args.out / "reward-tilt-table.tex").write_text(tilt_table(value))
            print(f"Wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}", flush=True)


if __name__ == "__main__":
    main()
