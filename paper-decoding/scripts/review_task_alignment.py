"""Task alignment of the MH-vs-SIR selection difference on the existing GSM8K candidate pools."""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT)]
from harness.gsm_rewards import rewards  # noqa: E402
from harness.selection_alignment import (length_strata, pool_classes, pool_shifts,  # noqa: E402
                                         within_pool_score_gap)
from scripts.output_evaluation.replay import BUDGETS, METHODS, METRICS, bootstrap_means  # noqa: E402

CONFIG = "experiments/certificates/gsm8k.json"
AUDIT = "results/certificates/gsm8k/record-audit.json"
CERT_CACHE = "results/certificates/gsm8k/certificate-cache.npz"
REPLAY_CACHE = "results/output-evaluation/gsm8k/replay-cache.npz"
RAW = "runs/certificates/gsm8k"
OUT_REL = "paper-decoding/review-experiment-design/task-alignment/gsm8k"
SOURCES = ["scripts/output_evaluation/replay.py", "harness/gsm_rewards.py",
           "harness/regularised_objective.py", "harness/selection_alignment.py",
           "harness/paired_objective.py", "scripts/certificates/common.py"]
ANALYSIS_M = [2, 3, 5, 9, 17]
SEED = 20261106
SIR_TOL = 1e-12
FIELDS = ["log_rho", "correct", "length", "short256", "invalid", "cap_terminated"]
ENDPOINTS = ["correct", "length", "correct_and_short256"]
CLASSES = ["all_incorrect", "mixed", "all_correct"]
TV_LABEL = "not marginal TV, target KL, or an attainable gain"


def _sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha(path):
    return _sha_bytes(Path(path).read_bytes())


def load_audit(root):
    path = Path(root) / AUDIT
    rows = json.loads(path.read_text())
    audit = {r["path"]: r["sha256"] for r in rows}
    if len(audit) != len(rows):
        raise ValueError(f"Duplicate paths in record audit: {path}")
    return audit


def _config(root):
    path = Path(root) / CONFIG
    c = json.loads(path.read_text())
    if c["task"] != "gsm8k" or c["n_max"] + 1 != BUDGETS[-1]:
        raise ValueError(f"Frozen GSM8K cohort with n_max {BUDGETS[-1] - 1} required: {path}")
    return c


def extract_candidates(root):
    root = Path(root)
    c = _config(root)
    prompts_path = root / c["prompts"]
    prompts = [json.loads(s) for s in prompts_path.read_text().splitlines() if s.strip()]
    ids = [p["prompt_id"] for p in prompts]
    if len(prompts) != c["prompt_count"] or len(set(ids)) != len(ids):
        raise ValueError(f"Prompt cohort incomplete or duplicated: {prompts_path}")
    audit = load_audit(root)
    for rel in audit:
        if not (root / rel).is_file():
            raise ValueError(f"Missing audited raw record: {rel}")
    W, P, N = len(c["weights"]), len(prompts), c["n_max"] + 1
    G = c["replications"] * c["groups_per_replication"]
    out = {k: np.zeros((W, P, G, N), dtype=float if k == "log_rho" else
                       np.int64 if k == "length" else bool) for k in FIELDS}
    expected = [(r, b, n) for r in range(c["replications"])
                for b in range(c["groups_per_replication"]) for n in range(N)]
    read = set()
    for wi, w in enumerate(c["weights"]):
        for pi, prompt in enumerate(prompts):
            folder = root / RAW / f"w{w:g}" / prompt["prompt_id"]
            rows = []
            for path in sorted(folder.glob("batch-*.json")):
                rel = str(path.relative_to(root))
                if rel not in audit:
                    raise ValueError(f"Raw record not in audit inventory: {rel}")
                raw = path.read_bytes()
                if _sha_bytes(raw) != audit[rel]:
                    raise ValueError(f"SHA-256 mismatch for audited raw record: {rel}")
                read.add(rel)
                rows += [(rel, r) for r in json.loads(raw)]
            rows.sort(key=lambda x: (x[1]["replication"], x[1]["block"], x[1]["proposal"]))
            if [(r["replication"], r["block"], r["proposal"]) for _, r in rows] != expected:
                raise ValueError(f"Incomplete or duplicate prompt pool: {folder.relative_to(root)}")
            for k, (rel, r) in enumerate(rows):
                where = f"{rel} (replication {r['replication']}, block {r['block']}, proposal {r['proposal']})"
                try:
                    m = rewards(r["text"], prompt["answer"], r["token_ids"], c["cap"], r["termination"])
                except ValueError as e:
                    raise ValueError(f"Frozen parser rejected {where}: {e}") from e
                if m != r["metrics"]:
                    raise ValueError(f"Saved GSM8K metrics differ from frozen parser: {where}")
                gi, n = divmod(k, N)
                out["log_rho"][wi, pi, gi, n] = r["log_rho"]
                for f in FIELDS[1:]:
                    out[f][wi, pi, gi, n] = m[f]
    if read != set(audit):
        missing = sorted(set(audit) - read)
        raise ValueError(f"Audit inventory and files read differ ({len(missing)} audited files "
                         f"not read), e.g. {missing[0] if missing else ''}")
    cert = root / CERT_CACHE
    with np.load(cert, allow_pickle=False) as z:
        if not (np.array_equal(z["prompt_ids"], ids) and np.array_equal(z["weights"], c["weights"])):
            raise ValueError(f"Prompt ids or weights differ from config: {cert}")
        if z["log_rho"].shape != out["log_rho"].shape or not np.array_equal(z["log_rho"], out["log_rho"]):
            raise ValueError(f"Raw log_rho differs from {cert}")
    out["prompt_ids"] = np.array(ids)
    out["weights"] = np.array(c["weights"], dtype=float)
    return out


def _pools(array, wi, M):
    return np.asarray(array)[wi, :, :, :M].reshape(-1, M)


def consistency_checks(candidates, replay_cache, bootstrap=10000):
    gm = np.asarray(replay_cache["group_metrics"])
    sel = np.asarray(replay_cache["selected_indices"])
    layout = ([int(b) for b in replay_cache["budgets"]], [str(m) for m in replay_cache["methods"]],
              [str(m) for m in replay_cache["metrics"]])
    if layout != (BUDGETS, METHODS, METRICS):
        raise ValueError(f"Replay cache layout differs from replay.py: {layout}")
    W, P, G, _ = candidates["log_rho"].shape
    if gm.shape[:3] != (W, P, G) or sel.shape[:3] != (W, P, G):
        raise ValueError(f"Replay cache shape {gm.shape[:3]} != candidate pools {(W, P, G)}")
    if not (np.array_equal(replay_cache["prompt_ids"], candidates["prompt_ids"])
            and np.array_equal(replay_cache["weights"], candidates["weights"])):
        raise ValueError("Replay cache prompt ids or weights differ from candidates")
    mh, sir = METHODS.index("mh"), METHODS.index("sir")
    cols = {"accuracy": METRICS.index("accuracy"), "length": METRICS.index("length")}
    sir_err = {k: 0.0 for k in cols}
    per_prompt = np.empty((P, W, len(ANALYSIS_M)))
    for wi, w in enumerate(candidates["weights"]):
        for mi, M in enumerate(ANALYSIS_M):
            b = BUDGETS.index(M)
            values = {"accuracy": _pools(candidates["correct"], wi, M).astype(float),
                      "length": _pools(candidates["length"], wi, M).astype(float)}
            shift = pool_shifts(_pools(candidates["log_rho"], wi, M), values)
            idx = sel[wi, :, :, b, 0].reshape(-1).astype(int)
            if idx.max() >= M:
                raise ValueError(f"MH selected index outside the first {M} candidates (w={w:g})")
            for name, j in cols.items():
                saved = gm[wi, :, :, b, sir, j].reshape(-1)
                diff = np.abs(shift[f"sir_{name}"] - saved)
                # Lengths ~1e3 are summed in a different order than replay.py, so scale the tolerance.
                tol = SIR_TOL * np.maximum(1.0, np.abs(saved)) if name == "length" else SIR_TOL
                if not np.all(diff <= tol):
                    raise ValueError(f"Integrated SIR {name} differs from replay cache at w={w:g}, "
                                     f"M={M}: max |diff| {diff.max():.3e} exceeds tolerance")
                sir_err[name] = max(sir_err[name], float(diff.max()))
                picked = values[name][np.arange(len(idx)), idx]
                if not np.array_equal(picked, gm[wi, :, :, b, mh, j].reshape(-1)):
                    raise ValueError(f"Replay MH {name} not reproduced by selected_indices at "
                                     f"w={w:g}, M={M}")
            diff = gm[wi, :, :, b, mh, cols["accuracy"]] - shift["mh_accuracy"].reshape(P, G)
            per_prompt[:, wi, mi] = diff.mean(axis=1)
    boot = bootstrap_means(per_prompt, bootstrap, rng_seed=[SEED, 1])
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    means = per_prompt.mean(axis=0)
    rows = [dict(weight=float(w), M=M, mean=float(means[wi, mi]), lo=float(lo[wi, mi]),
                 hi=float(hi[wi, mi]), contains_zero=bool(lo[wi, mi] <= 0 <= hi[wi, mi]))
            for wi, w in enumerate(candidates["weights"]) for mi, M in enumerate(ANALYSIS_M)]
    return dict(sir_max_abs_error=sir_err,
                sir_tolerance=dict(accuracy=f"absolute {SIR_TOL:g}",
                                   length=f"{SIR_TOL:g} * max(1, |replay value|)"),
                mh_reproduced_exactly=True,
                sampled_minus_integrated_mh_accuracy=rows,
                bootstrap=dict(draws=bootstrap, seed=[SEED, 1]))


def _mean_or_nan(x):
    return float(np.mean(x)) if len(x) else math.nan


def analyse(candidates, bootstrap=10000):
    W, P, G, _ = candidates["log_rho"].shape
    per_prompt = np.empty((P, W, len(ANALYSIS_M), len(ENDPOINTS)))
    pooled = {}
    for wi in range(W):
        for mi, M in enumerate(ANALYSIS_M):
            log_rho = _pools(candidates["log_rho"], wi, M)
            correct = _pools(candidates["correct"], wi, M).astype(bool)
            length = _pools(candidates["length"], wi, M).astype(float)
            short = _pools(candidates["short256"], wi, M).astype(bool)
            values = dict(correct=correct.astype(float), length=length,
                          correct_and_short256=(correct & short).astype(float))
            shift = pool_shifts(log_rho, values)
            for k, name in enumerate(ENDPOINTS):
                per_prompt[:, wi, mi, k] = shift[name].reshape(P, G).mean(axis=1)
            pooled[wi, mi] = (shift, pool_classes(correct), within_pool_score_gap(log_rho, correct),
                              length_strata(length))
    boot = bootstrap_means(per_prompt, bootstrap, rng_seed=SEED)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    means = per_prompt.mean(axis=0)
    rows = []
    for wi, w in enumerate(candidates["weights"]):
        for mi, M in enumerate(ANALYSIS_M):
            shift, cls, gap, strata = pooled[wi, mi]
            tv, dc = shift["selection_tv"], shift["correct"]
            mixed = cls == 1
            row = dict(weight=float(w), M=M, prompts=P, pools=P * G)
            for k, name in enumerate(ENDPOINTS):
                row.update({f"delta_{name}": float(means[wi, mi, k]),
                            f"delta_{name}_lo": float(lo[wi, mi, k]),
                            f"delta_{name}_hi": float(hi[wi, mi, k])})
            row.update(mh_correct=float(shift["mh_correct"].mean()),
                       sir_correct=float(shift["sir_correct"].mean()),
                       mixed_fraction=float(mixed.mean()))
            row.update({f"pools_{c}": int((cls == i).sum()) for i, c in enumerate(CLASSES)})
            row["pools_equal_log_weight"] = int((np.ptp(_pools(candidates["log_rho"], wi, M), axis=1) == 0).sum())
            row["selection_tv_mean"] = float(tv.mean())
            row.update({f"selection_tv_mean_{c}": _mean_or_nan(tv[cls == i])
                        for i, c in enumerate(CLASSES)})
            row["mixed_selection_tv_share"] = float(tv[mixed].sum() / tv.sum()) if tv.sum() > 0 else math.nan
            row["mixed_log_rho_gap"] = _mean_or_nan(gap[mixed])
            row["mixed_delta_correct_positive_fraction"] = _mean_or_nan(dc[mixed] > 0)
            for k in range(3):
                row[f"stratum{k}_pools"] = int((strata == k).sum())
                row[f"stratum{k}_delta_correct"] = _mean_or_nan(dc[strata == k])
            rows.append(row)
    return rows


def _cell(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _atomic_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_json(path, value):
    _atomic_text(path, json.dumps(_clean(value), indent=1, allow_nan=False) + "\n")


def _write_csv(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(rows[0]))
        w.writerows([_cell(v) for v in r.values()] for r in rows)
    tmp.replace(path)


def _f(x, spec="+.4f"):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def _ci(r, name, spec="+.4f"):
    return f"{_f(r[f'delta_{name}'], spec)} [{_f(r[f'delta_{name}_lo'], spec)}, {_f(r[f'delta_{name}_hi'], spec)}]"


def build_report(rows, checks, meta):
    L = ["# GSM8K task alignment of the MH-vs-SIR selection difference", "",
         f"{meta['prompts']:,} prompts × {meta['groups']} groups per prompt, weights "
         f"{', '.join(f'{w:g}' for w in meta['weights'])}; {meta['raw_files']:,} checksum-verified raw "
         f"files, {meta['responses']:,} responses with metrics recomputed by the frozen parser. "
         "Each pool is the first M candidates of a 17-candidate group (M = candidate count: MH uses the "
         "proposal-initialised state plus M−1 proposals).", "",
         "For each pool, Δ_metric = Σ_i (a^MH_i − a^SIR_i) metric_i, where a^SIR is the exact SIR weights "
         "and a^MH is the order-averaged (priority) MH selection law, which equals proposal-initialised "
         "MH's marginal law for iid pools but is not its conditional law for one fixed candidate order. "
         "Δ integrates out both selection rules and estimates the same "
         "population contrast as the sampled replay (MH minus SIR in results/output-evaluation/gsm8k), "
         "without the selection noise of one sampled index per pool. Integrating out the selection rule "
         "can improve precision; it cannot turn a small true gain into a large gain.", "",
         "`correct_and_short256` (exploratory endpoint) is correct AND fewer than 256 response tokens. "
         "The 256-token threshold "
         "is the frozen reward convention `short256` in harness/gsm_rewards.py; it was not selected on "
         "test data.", "",
         f"Intervals: 95% percentile, paired whole-prompt bootstrap (all {meta['groups']} pools of a "
         f"prompt resampled together; the estimand is the prompt-level mean over its pools), "
         f"{meta['bootstrap']:,} draws, seed {SEED}, one resample shared across weights, M and metrics. "
         "Pointwise and descriptive, with no multiplicity correction.", "",
         f"Conditional selection TV (`selection_tv`, ½ Σ_i |a^MH_i − a^SIR_i| within a pool) is {TV_LABEL}.",
         "", "Subgroup and strata results (pool classes, mixed-pool shares, log-rho gaps, length strata) "
         "are exploratory on the existing test set: they were not pre-specified and no held-out data "
         "was used. Pool classes use the correctness of the M candidates; pure pools have Δ_correct = 0 "
         "exactly. The mixed-pool log-rho gap is mean log rho of correct minus incorrect candidates.", "",
         "Equal-log-weight pools (all M log rho identical) are counted separately: there integrated MH = "
         "SIR = uniform, so their Δ and selection TV are exactly 0.", ""]
    for w in meta["weights"]:
        rr = [r for r in rows if r["weight"] == float(w)]
        L += [f"## w = {w:g}", "",
              "| M | Δ correct [95% CI] | Δ length [95% CI] | Δ correct∧short256, exploratory [95% CI] | "
              "MH / SIR accuracy |", "|---:|---|---|---|---|"]
        for r in rr:
            L.append(f"| {r['M']} | {_ci(r, 'correct')} | {_ci(r, 'length', '+.2f')} | "
                     f"{_ci(r, 'correct_and_short256')} | {_f(r['mh_correct'], '.4f')} / "
                     f"{_f(r['sir_correct'], '.4f')} |")
        L += ["", f"Pool classes and conditional selection TV ({TV_LABEL}); exploratory:", "",
              "| M | mixed fraction | equal-log-weight pools | mean TV all-incorrect / mixed / all-correct | "
              "mixed share of total TV | mixed log-rho gap | mixed pools with Δ correct > 0 |",
              "|---:|---:|---:|---|---:|---:|---:|"]
        for r in rr:
            tv = " / ".join(_f(r[f"selection_tv_mean_{c}"], ".4f") for c in CLASSES)
            L.append(f"| {r['M']} | {_f(r['mixed_fraction'], '.4f')} | {r['pools_equal_log_weight']:,} | {tv} | "
                     f"{_f(r['mixed_selection_tv_share'], '.4f')} | {_f(r['mixed_log_rho_gap'], '+.3f')} | "
                     f"{_f(r['mixed_delta_correct_positive_fraction'], '.4f')} |")
        L += ["", "Δ correct by pool-median length tertile (short / middle / long); exploratory; "
              "pool counts in brackets:", "", "| M | stratum 0 | stratum 1 | stratum 2 |", "|---:|---|---|---|"]
        for r in rr:
            cells = []
            for k in range(3):
                n = r[f"stratum{k}_pools"]
                cells.append("empty (0 pools)" if n == 0 else f"{_f(r[f'stratum{k}_delta_correct'])} ({n:,})")
            L.append(f"| {r['M']} | " + " | ".join(cells) + " |")
        L.append("")
    err = checks["sir_max_abs_error"]
    n_ci = len(checks["sampled_minus_integrated_mh_accuracy"])
    chance = n_ci * 0.05
    chance = "about one exclusion is" if 0.5 <= chance < 1.5 else f"about {chance:g} exclusions are"
    L += ["## Consistency with the archived replay", "",
          f"Integrated SIR accuracy and length equal the replay cache for every group at M ∈ "
          f"{{{', '.join(map(str, ANALYSIS_M))}}} (max |diff| accuracy {err['accuracy']:.2e}, length "
          f"{err['length']:.2e}; tolerance {SIR_TOL:g} absolute for accuracy, {SIR_TOL:g} × max(1, |value|) "
          "for length). The replay MH metrics are reproduced exactly by "
          "the archived MH indices.", "",
          f"Sampled MH replay minus integrated MH accuracy (expected to contain 0; {n_ci} pointwise 95% "
          f"intervals; {chance} expected by chance):", "",
          "| w | M | mean [95% CI] | contains 0 |", "|---:|---:|---|---|"]
    for r in checks["sampled_minus_integrated_mh_accuracy"]:
        L.append(f"| {r['weight']:g} | {r['M']} | {_f(r['mean'])} [{_f(r['lo'])}, {_f(r['hi'])}] | "
                 f"{'yes' if r['contains_zero'] else 'no'} |")
    L += ["", "Full rows: alignment.csv and summary.json. Hashes of the driver, every input and the "
          "imported sources: provenance.json."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args(argv)
    root = a.root.resolve()
    start = time.monotonic()
    try:
        audit = load_audit(root)
    except (OSError, ValueError) as e:
        print(f"Cannot read record audit: {e}", file=sys.stderr)
        return 1
    missing = [rel for rel in audit if not (root / rel).is_file()]
    if missing:
        print(f"Raw GSM8K records are absent or incomplete at {root / RAW}: {len(missing)} of "
              f"{len(audit)} audited files are missing. The archived records must be restored first; "
              "nothing was written.", file=sys.stderr)
        return 2
    try:
        candidates = extract_candidates(root)
        with np.load(root / REPLAY_CACHE, allow_pickle=False) as z:
            cache = {k: z[k] for k in z.files}
        checks = consistency_checks(candidates, cache, bootstrap=a.bootstrap)
        rows = analyse(candidates, bootstrap=a.bootstrap)
    except ValueError as e:
        print(f"Integrity check failed: {e}", file=sys.stderr)
        return 1
    config = json.loads((root / CONFIG).read_text())
    inputs = {p: _sha(root / p) for p in [CONFIG, config["prompts"], AUDIT, CERT_CACHE, REPLAY_CACHE]}
    script_sha = _sha(__file__)
    arguments = dict(argv=list(sys.argv[1:] if argv is None else argv), root=str(root),
                     bootstrap=a.bootstrap)
    W, P, G, N = candidates["log_rho"].shape
    meta = dict(prompts=P, groups=G, weights=[float(w) for w in candidates["weights"]],
                raw_files=len(audit), responses=W * P * G * N, bootstrap=a.bootstrap)

    out = root / OUT_REL
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "candidate-cache.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **candidates)
    tmp.replace(out / "candidate-cache.npz")
    _write_csv(out / "alignment.csv", rows)
    common = dict(script_sha256=script_sha, input_sha256=inputs,
                  source_sha256={p: _sha(ROOT / p) for p in SOURCES})
    _atomic_json(out / "provenance.json", dict(
        **common, raw_record_sha256=audit, candidate_cache_sha256=_sha(out / "candidate-cache.npz"),
        raw_records=dict(directory=RAW, files=len(audit), responses=meta["responses"],
                         verified="every audited file exists, matches its SHA-256 and was read"),
        numpy_version=np.__version__, seconds=time.monotonic() - start, arguments=arguments))
    _atomic_json(out / "summary.json", dict(
        task="gsm8k", **common, provenance_sha256=_sha(out / "provenance.json"), **meta, M=ANALYSIS_M,
        bootstrap_spec=dict(draws=a.bootstrap, seed=SEED, unit="whole prompt retaining all pools",
                            interval="paired pointwise 95% percentile; descriptive"),
        labels=dict(selection_tv=TV_LABEL, strata="exploratory", correct_and_short256="exploratory"),
        rows=rows, consistency=checks))
    _atomic_text(out / "REPORT.md", build_report(rows, checks, meta))
    print(f"Wrote {out} ({len(rows)} rows, {time.monotonic() - start:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
