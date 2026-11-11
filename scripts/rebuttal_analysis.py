"""Reproduce the additional comparisons in Corollary 1 and Appendix G.

All jobs run sequentially on one CPU thread. They use recorded numerical
caches and exact finite-support laws, without model inference or training.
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

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp
from scipy.stats import binom, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.llm_tree import direct_sir, kl, mh_laws, sir_laws
import experiment


def priority_probabilities(log_weights):
    """Integrate random-order MH selection, conditional on the unordered pool.

    This is the priority representation in the paper, not fixed-order MH.
    Its marginal over iid candidate pools equals ordinary proposal-started MH.
    The integrand has degree M-1, so ceil(M/2) Gauss nodes integrate it exactly
    in exact arithmetic. No fitted proposal or target law is used.
    """
    m = log_weights.shape[-1]
    weights = np.exp(log_weights - log_weights.max(axis=-1, keepdims=True))
    nodes, quadrature = leggauss((m + 1) // 2)
    probabilities = np.zeros_like(weights)
    for t, v in zip((nodes + 1) / 2, quadrature / 2):
        factors = 1 - t * weights
        probabilities += v * weights * factors.prod(axis=-1, keepdims=True) / factors
    assert np.max(np.abs(probabilities.sum(axis=-1) - 1)) < 1e-12
    return probabilities


def ordered_mh_probabilities(log_weights):
    probabilities = np.zeros(len(log_weights))
    probabilities[0] = 1
    for j in range(1, len(log_weights)):
        acceptance = np.exp(np.minimum(0, log_weights[j] - log_weights[:j]))
        probabilities[j] = np.dot(probabilities[:j], acceptance)
        probabilities[:j] *= 1 - acceptance
    return probabilities


def verify_priority():
    rng = np.random.default_rng(20261106)
    max_priority_residual = 0.0
    min_gap_margin = math.inf
    for m in range(2, 6):
        for _ in range(10):
            logs = rng.normal(0, 2, m)
            exact = np.zeros(m)
            for order in itertools.permutations(range(m)):
                order = np.array(order)
                exact[order] += ordered_mh_probabilities(logs[order]) / math.factorial(
                    m
                )
            residual = np.max(np.abs(exact - priority_probabilities(logs)))
            max_priority_residual = max(max_priority_residual, float(residual))
            assert residual < 1e-12
            q = rng.dirichlet(np.ones(4))
            r = rng.normal(0, 1.5, 4)
            logp = np.log(q) + r
            logp -= np.logaddexp.reduce(logp)
            h = mh_laws(q, r, [m])[0][m]
            s = direct_sir(q, r, m)
            gap = kl(s, logp) - kl(h, logp)
            margin = gap - kl(s, np.log(h))
            min_gap_margin = min(min_gap_margin, margin)
            assert margin > -1e-12
            for cutoff in r:
                event = r >= cutoff
                assert s[event].sum() <= h[event].sum() + 1e-12
                assert h[event].sum() <= np.exp(logp[event]).sum() + 1e-12
    return dict(
        priority_vs_permutation_max_error=max_priority_residual,
        gap_minus_kl_s_to_h_minimum=min_gap_margin,
        finite_instances=40,
    )


def gap_sandwich():
    rng = np.random.default_rng(20261107)
    minimum_margins = [math.inf, math.inf]
    maximum_entropy_residual = 0.0
    for m in [2, 3, 5]:
        for trial in range(15):
            q = rng.dirichlet(np.ones(4))
            lr = rng.normal(0, 3, 4)
            if trial == 0:
                lr[:] = 0.0
            elif trial == 1:
                lr = np.array([-1.0, -1.0, 0.0, 0.0])
            lp = np.log(q) + lr
            lp -= logsumexp(lp)
            h = mh_laws(q, lr, [m])[0][m]
            s = direct_sir(q, lr, m)
            gap = kl(s, lp) - kl(h, lp)
            log_shift = float(np.dot(h - s, lr))
            margins = [gap - kl(s, np.log(h)), log_shift - kl(h, np.log(s)) - gap]
            assert min(margins) > -1e-11
            minimum_margins = [min(a, b) for a, b in zip(minimum_margins, margins)]
    for m in [2, 3, 5, 9, 17]:
        logs = rng.normal(0, 10, size=(100, m))
        logs[0, :] = 0.0
        logs[1, :] = np.arange(m) % 2
        centered = logs - logs.max(axis=1, keepdims=True)
        h = priority_probabilities(logs)
        s = np.exp(centered)
        s /= s.sum(axis=1, keepdims=True)
        shift = ((h - s) * centered).sum(axis=1)
        entropy_s = -(s * np.log(s)).sum(axis=1)
        entropy_h = -(h * np.log(h)).sum(axis=1)
        relative = (h * (np.log(h) - np.log(s))).sum(axis=1)
        residual = np.max(np.abs(shift - (entropy_s - entropy_h - relative)))
        maximum_entropy_residual = max(maximum_entropy_residual, float(residual))
        assert shift.min() > -1e-11 and shift.max() <= np.log(m) + 1e-11
        assert residual < 1e-10
    rows = []

    def bernoulli_kl(a, b):
        if a == 0:
            return -math.log1p(-b)
        if a == 1:
            return -math.log(b)
        return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))

    def mean_interval(value, n):
        c = math.log(60 / 0.05) / n
        if value == 0:
            return (0.0, -math.expm1(-c))
        if value == 1:
            return (math.exp(-c), 1.0)
        lo, hi = (0.0, value)
        for _ in range(70):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            if bernoulli_kl(value, mid) > c:
                lo = mid
            else:
                hi = mid
        lower = lo
        lo, hi = (value, 1.0)
        for _ in range(70):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            if bernoulli_kl(value, mid) > c:
                hi = mid
            else:
                lo = mid
        return (lower, hi)

    for value in [0.0, 0.001, 0.03, 0.2, 0.5, 0.8, 0.999, 1.0]:
        lo, hi = mean_interval(value, 5276)
        assert lo <= value <= hi
        radius = math.sqrt(math.log(60 / 0.05) / (2 * 5276))
        assert (
            lo >= max(0.0, value - radius) - 1e-12
            and hi <= min(1.0, value + radius) + 1e-12
        )
    for task in ["gsm8k", "hh-rlhf-gpt2"]:
        path = ROOT / "results/certificates" / task / "certificate-cache.npz"
        provenance = json.loads((path.parent / "cache-provenance.json").read_text())
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == provenance["cache_sha256"]
        )
        with np.load(path, allow_pickle=False) as saved:
            logs, weights = (saved["log_rho"], saved["weights"])
        threshold = np.quantile(logs[:, :, :4, :].reshape(3, 1319, -1), 0.75, axis=-1)
        n_lower, n_upper = (1319 * 4, 1319 * 4)
        lower_radius = np.sqrt(np.log(60 / 0.05) / (2 * n_lower))
        upper_base_radius = np.sqrt(np.log(60 / 0.05) / (2 * n_upper))
        for m in [2, 3, 5, 9, 17]:
            l = logs[..., :m]
            centered = l - l.max(axis=-1, keepdims=True)
            ph = priority_probabilities(l)
            ps = np.exp(centered)
            ps /= ps.sum(axis=-1, keepdims=True)
            shift = ((ph - ps) * centered).sum(axis=-1)
            assert shift.min() > -1e-11 and shift.max() <= np.log(m) + 1e-11
            event = l[:, :, 4:, :] >= threshold[:, :, None, None]
            difference = ((ph[:, :, 4:, :] - ps[:, :, 4:, :]) * event).sum(axis=-1)
            for wi, w in enumerate(weights):
                d = float(difference[wi].mean())
                log_gain = float(shift[wi, :, 4:].mean())
                event_lower, _ = mean_interval(d, n_lower)
                kl_lower = 2 * event_lower**2
                _, scaled_upper = mean_interval(log_gain / np.log(m), n_upper)
                log_gain_upper = np.log(m) * scaled_upper
                kl_upper = log_gain_upper - kl_lower
                assert kl_upper >= kl_lower - 1e-10
                rows.append(
                    dict(
                        task=task,
                        weight=float(w),
                        M=m,
                        estimated_mean_log_weight_shift=log_gain,
                        mean_upper_weight_event_error_reduction=d,
                        simultaneous_95_kl_gap_lower=kl_lower,
                        simultaneous_95_kl_gap_upper=kl_upper,
                        simultaneous_95_event_error_reduction_lower=event_lower,
                        simultaneous_95_mean_log_shift_upper=float(log_gain_upper),
                        lower_evaluation_pools=n_lower,
                        upper_evaluation_pools=n_upper,
                        lower_event_hoeffding_radius=float(lower_radius),
                        upper_log_shift_hoeffding_radius=float(
                            np.log(m) * upper_base_radius
                        ),
                    )
                )
    return dict(
        rows=rows,
        familywise_error=0.05,
        one_sided_bounds_in_family=60,
        confidence_method="Bernoulli-KL Chernoff inversion for independent bounded [0,1] variables. g_M is scaled by log M. Both endpoints are at least as tight as the elementary Hoeffding bounds. Prompt distributions may be non-identical.",
        population_identity="KL(S||H) <= KL(S||p)-KL(H||p) <= E_H log rho-E_S log rho-KL(H||S)",
        bounded_pool_statistic="With alpha=priority selection probabilities and beta=SIR probabilities, g=sum((alpha-beta)*log rho)=Entropy(beta)-Entropy(alpha)-KL(alpha||beta), and 0<=g<=log M.",
        scope="Simultaneous bounds for all 30 task/weight/budget rows, using 60 one-sided bounded-mean Chernoff events. Confidence is conditional on the fixed prompts/checkpoints and independent pilot groups 0-3, which define event thresholds. Both lower and upper statistics use groups 4-7. These bound average marginal KL differences, not residual errors or raw rewards. No empirical proposal is fitted.",
        numerical_checks=dict(
            exact_finite_instances=45,
            minimum_lower_and_upper_margins=minimum_margins,
            fixed_pools=500,
            maximum_entropy_identity_residual=maximum_entropy_residual,
        ),
    )


def refine_long_budgets():
    from scipy.stats import binom

    rows = []
    budgets = list(range(1, 130))
    for n, delta in itertools.product([1, 4, 16, 64, 256], [0.5, 1.0, 1.5]):
        c = np.log(np.cosh(delta))
        gamma = np.exp(c) / (1 + np.exp(c))
        k = np.arange(n + 1)
        q = np.exp(binom.logpmf(k, n, gamma))
        q /= q.sum()
        lp = binom.logpmf(k, n, 0.5)
        lp -= logsumexp(lp)
        p = np.exp(lp)
        lr = -c * k
        h, _ = mh_laws(q, lr, budgets)
        s, diag = sir_laws(q, lr, budgets, tolerance=1e-13)
        ht = {m: float(np.abs(h[m] - p).sum() / 2) for m in budgets}
        st = {m: float(np.abs(s[m] - p).sum() / 2) for m in budgets}
        mh_budget = next((m for m in budgets if ht[m] <= 0.01), None)
        sir_budget = next((m for m in budgets if st[m] <= 0.01), None)
        rows.append(
            dict(
                length=2 * n,
                delta=delta,
                tv_tolerance=0.01,
                minimum_tested_mh_budget=mh_budget,
                minimum_tested_sir_budget=sir_budget,
                sir_to_mh_budget_ratio=sir_budget / mh_budget
                if mh_budget is not None and sir_budget is not None
                else None,
                mh_tv_at_crossing=ht.get(mh_budget),
                mh_tv_before_crossing=ht.get(mh_budget - 1)
                if mh_budget is not None
                else None,
                sir_tv_at_crossing=st.get(sir_budget),
                sir_tv_before_crossing=st.get(sir_budget - 1)
                if sir_budget is not None
                else None,
                mh_tv_at_M9=ht[9],
                sir_tv_at_M9=st[9],
                mh_tv_at_max_budget=ht[129],
                sir_tv_at_max_budget=st[129],
                all_integer_budgets_checked=[1, 129],
                sir_quadrature=diag,
            )
        )
    return dict(
        rows=rows,
        scope="All integer budgets 1-129 checked in all 15 length/disagreement settings. Null minimum budgets mean the TV tolerance was not reached by 129 candidates. These are numerical threshold crossings, not LLM latency measurements.",
    )


def comparison_table(rows):
    """Format Table 1 with outward-rounded confidence endpoints."""
    selected = {(r["task"], r["M"]): r for r in rows if r["weight"] == 0.5}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{\textbf{MH--SIR comparison on complete responses at $w_1=0.5$.} Intervals for the mean KL advantage (nats) are rounded outward, with joint 95\% coverage over all 30 comparisons.}",
        r"\label{tab:rebuttal-summary}",
        r"\small",
        r"\begin{tabular}{rrr}",
        r"\toprule",
        r"$M$ & GSM8K KL bounds & HH-RLHF KL bounds\\",
        r"\midrule",
    ]
    for m in [2, 3, 5, 9, 17]:
        cells = [str(m)]
        for task in ["gsm8k", "hh-rlhf-gpt2"]:
            row = selected[task, m]
            lower = math.floor(row["simultaneous_95_kl_gap_lower"] * 1e5) / 1e5
            upper = math.ceil(row["simultaneous_95_kl_gap_upper"] * 1e4) / 1e4
            cells += [
                f"$[{lower:.5f},{upper:.4f}]$",
            ]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)


def checked_cache(folder, filename, provenance):
    path = folder / filename
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    assert checksum == json.loads((folder / provenance).read_text())["cache_sha256"]
    return (path, checksum)


def diagnostics(task):
    folder = ROOT / "results/certificates" / task
    path, checksum = checked_cache(
        folder, "certificate-cache.npz", "cache-provenance.json"
    )
    with np.load(path, allow_pickle=False) as saved:
        logs, weights = (saved["log_rho"], saved["weights"])
    small = logs[:, :, 0, :5].std(axis=-1, ddof=1)
    reference = logs[:, :, 1:, :].reshape(3, 1319, 119).std(axis=-1, ddof=1)
    return {
        "task": task,
        "cache_sha256": checksum,
        "pool_size": 5,
        "independent_reference_draws": 119,
        "prompt_weight_pairs": int(small.size),
        "spearman_log_weight_sd": float(
            spearmanr(small.ravel(), reference.ravel()).statistic
        ),
        "per_weight_spearman": {
            str(w): float(spearmanr(small[i], reference[i]).statistic)
            for i, w in enumerate(weights)
        },
        "scope": "Correlation across prompt-weight settings between two empirical dispersion estimates. This does not identify the theoretical regime or certify target coverage.",
    }


def hh_heldout():
    folder = ROOT / "results/output-evaluation/hh-rlhf-gpt2"
    path, checksum = checked_cache(folder, "replay-cache.npz", "provenance.json")
    with np.load(path, allow_pickle=False) as saved:
        g = saved["group_metrics"]
        methods, metrics, budgets = map(
            list, (saved["methods"], saved["metrics"], saved["budgets"])
        )
        weights = saved["weights"]
    q, mh = (methods.index("q"), methods.index("mh"))
    first, last = (budgets.index(1), budgets.index(17))
    lr = metrics.index("selected_log_rho")
    n = g.shape[1]
    rng = np.random.default_rng(20261109)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=1000) / n
    rows = []
    for wi, w in enumerate(weights):
        train_lr = g[wi, :, :4, first, q, lr]
        centered = train_lr - train_lr.mean(axis=1, keepdims=True)
        denominator = (centered**2).sum(axis=1)
        shift = (g[wi, :, 4:, last, mh, :] - g[wi, :, 4:, first, q, :]).mean(axis=1)
        delta_lr = shift[:, lr]
        for metric in ["helpfulness", "harmlessness"]:
            index = metrics.index(metric)
            train = g[wi, :, :4, first, q, index]
            numerator = (centered * (train - train.mean(axis=1, keepdims=True))).sum(
                axis=1
            )
            slope = numerator.sum() / denominator.sum()
            slope_boot = boot @ numerator / (boot @ denominator)
            predicted = slope * delta_lr.mean()
            actual = shift[:, index]
            residuals = boot @ actual - slope_boot * (boot @ delta_lr)
            rows.append(
                {
                    "weight": float(w),
                    "metric": metric,
                    "M": 17,
                    "fitted_slope_per_nat": float(slope),
                    "predicted_mh_minus_q": float(predicted),
                    "observed_mh_minus_q": float(actual.mean()),
                    "observed_minus_predicted": float(actual.mean() - predicted),
                    "descriptive_95_residual_interval": np.quantile(
                        residuals, [0.025, 0.975]
                    ).tolist(),
                }
            )
    return {
        "cache_sha256": checksum,
        "rows": rows,
        "scope": "Within-prompt regression fitted on groups 1-4 and evaluated on groups 5-8 of the same prompts. Predictions use the observed held-out log-weight shift. These are descriptive conditional forecasts, not a theorem or validation on new prompts.",
    }


def length_grid():
    """Exact module weights with quadrature convergence checks for SIR."""
    budgets = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025]
    rows, checks = [], []
    for delta in [0.5, 1.0, 1.5]:
        c = np.log(np.cosh(delta))
        gamma = np.exp(c) / (1 + np.exp(c))
        for n in [1, 4, 16, 64, 256]:
            k = np.arange(n + 1)
            q = np.exp(binom.logpmf(k, n, gamma))
            q /= q.sum()
            logp = binom.logpmf(k, n, 0.5)
            logp -= np.logaddexp.reduce(logp)
            log_rho = -c * k
            identity = np.log(q) + log_rho
            identity -= np.logaddexp.reduce(identity)
            assert np.max(np.abs(identity - logp)) < 1e-10
            mh, mh_error = mh_laws(q, log_rho, budgets)
            sir, integration = sir_laws(q, log_rho, budgets)
            tighter, _ = sir_laws(q, log_rho, budgets, tolerance=1e-13)
            stability = max(float(np.abs(sir[m] - tighter[m]).sum()) for m in budgets)
            assert stability < 1e-10
            checks.append(
                dict(
                    delta=delta,
                    modules=n,
                    mh_normalization_error=mh_error,
                    sir_tighter_l1_change=stability,
                    quadrature=integration,
                )
            )
            for m in budgets:
                p = np.exp(logp)
                dh, ds = kl(mh[m], logp), kl(sir[m], logp)
                th = float(np.abs(mh[m] - p).sum() / 2)
                ts = float(np.abs(sir[m] - p).sum() / 2)
                assert dh <= ds + 1e-10 and th <= ts + 1e-10
                rows.append(
                    dict(
                        delta=delta,
                        modules=n,
                        response_length=2 * n,
                        M=m,
                        target_to_proposal_kl=float(n * np.log(np.cosh(c / 2))),
                        mh_kl=dh,
                        sir_kl=ds,
                        kl_gap=ds - dh,
                        mh_tv=th,
                        sir_tv=ts,
                        tv_gap=ts - th,
                    )
                )
    return dict(
        family="Independent copies of the two-token module, with N+1 exact weight levels at response length 2N.",
        scope="Controlled synthetic targets. Divergences of the weight laws equal full-response divergences. SIR integration is checked at tighter tolerance.",
        checks=checks,
        rows=rows,
    )


def smc_coverage():
    """Reconstruct the 23 archived policies, without repeating SMC sampling."""
    path = ROOT / "paper-decoding/enumerable-follow-up/results/pairwise-differences.csv"
    comparisons = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if {row["method_a"], row["method_b"]} != {"smc_adaptive", "mh"} or int(
                row["budget"]
            ) != 9:
                continue
            key = row["config"], int(row["policy_seed"])
            if key not in comparisons or int(row["n"]) > int(comparisons[key]["n"]):
                comparisons[key] = row
    assert len(comparisons) == 23
    rows = []
    for (config, seed), comparison in sorted(comparisons.items()):
        cfg = next(c for c in experiment.CONFIGS if c["name"] == config)
        problem = experiment.build(cfg, np.random.default_rng(seed))
        q, lp = problem["q"], problem["logpstar"]
        p = np.exp(lp)
        sign = 1 if comparison["method_a"] == "smc_adaptive" else -1
        interval = [float(comparison["ci_lower"]), float(comparison["ci_upper"])]
        if sign < 0:
            interval = [-interval[1], -interval[0]]
        rows.append(
            dict(
                config=config,
                seed=seed,
                states=len(q),
                horizon=cfg["T"],
                kl_q_to_p=kl(q, lp),
                kl_p_to_q=kl(p, np.log(q)),
                iid_selector_full_tv_lower_bound_t9=float(
                    np.maximum(p - 9 * q, 0).sum()
                ),
                smc_minus_mh_binned_tv=sign * float(comparison["difference_a_minus_b"]),
                paired_ci=interval,
                algorithm_runs_per_batch=int(comparison["n"]),
            )
        )
    return dict(
        rows=rows,
        pairwise_csv_text_sha256=hashlib.sha256(path.read_text().encode()).hexdigest(),
        scope="Exact full-TV coverage lower bounds paired with archived estimated binned-TV differences. These are different metrics. The association is descriptive and does not establish a universal SMC crossover rule.",
    )


def pool_diagnostics():
    return dict(
        diagnostics=[diagnostics(task) for task in ["gsm8k", "hh-rlhf-gpt2"]],
        hh_heldout=hh_heldout(),
    )


def bounds():
    result = gap_sandwich()
    result["priority_representation_checks"] = verify_priority()
    return result


JOBS = {
    "bounds": bounds,
    "length-grid": length_grid,
    "equal-error-budgets": refine_long_budgets,
    "smc-coverage": smc_coverage,
    "pool-diagnostics": pool_diagnostics,
}


def compare(actual, expected, path="result"):
    """Compare replayed numbers with the distributed references."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, f"{path}[{index}]")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), (
            path,
            actual,
            expected,
        )
    else:
        assert actual == expected, (path, actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["all", *JOBS], default="all", nargs="?")
    parser.add_argument("--out", type=Path, default=ROOT / "results/rebuttal")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Recompute and compare with saved outputs without overwriting them.",
    )
    args = parser.parse_args()
    names = list(JOBS) if args.job == "all" else [args.job]
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        value = JOBS[name]()
        path = args.out / f"{name}.json"
        if args.check:
            compare(value, json.loads(path.read_text()))
            if name == "bounds":
                assert (
                    args.out / "comparison-table.tex"
                ).read_text() == comparison_table(value["rows"])
            print(f"Verified {name}", flush=True)
        else:
            path.write_text(json.dumps(value, indent=2) + "\n")
            if name == "bounds":
                (args.out / "comparison-table.tex").write_text(
                    comparison_table(value["rows"])
                )
                write_csv(
                    args.out / "full-response-bounds.csv",
                    value["rows"],
                    [
                        "task",
                        "weight",
                        "M",
                        "simultaneous_95_kl_gap_lower",
                        "simultaneous_95_kl_gap_upper",
                        "mean_upper_weight_event_error_reduction",
                    ],
                )
            if name == "equal-error-budgets":
                write_csv(
                    args.out / "equal-error-budgets.csv",
                    value["rows"],
                    [
                        "length",
                        "delta",
                        "tv_tolerance",
                        "minimum_tested_mh_budget",
                        "minimum_tested_sir_budget",
                        "mh_tv_at_M9",
                        "sir_tv_at_M9",
                    ],
                )
            if name == "length-grid":
                with (args.out / "length-disagreement-M9.csv").open(
                    "w", newline=""
                ) as stream:
                    fields = [
                        "response_length",
                        "delta",
                        "M",
                        "mh_tv",
                        "sir_tv",
                        "tv_gap",
                    ]
                    writer = csv.DictWriter(
                        stream, fieldnames=fields, lineterminator="\n"
                    )
                    writer.writeheader()
                    writer.writerows(
                        {key: row[key] for key in fields}
                        for row in value["rows"]
                        if row["M"] == 9
                    )
            print(f"Wrote {name}", flush=True)


if __name__ == "__main__":
    main()
