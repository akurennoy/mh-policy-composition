import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R)]
from harness.gsm_rewards import rewards
from harness.selection_alignment import pool_shifts
from scripts.output_evaluation import replay

DRIVER = R / "paper-decoding" / "scripts" / "review_task_alignment.py"
OUT_REL = Path("paper-decoding/review-experiment-design/task-alignment/gsm8k")
CAP = 1024
ROW_KEYS = ["weight", "M", "delta_correct", "delta_correct_lo", "delta_correct_hi",
            "delta_length", "delta_length_lo", "delta_length_hi",
            "delta_correct_and_short256", "delta_correct_and_short256_lo",
            "delta_correct_and_short256_hi", "mixed_fraction",
            "selection_tv_mean_all_incorrect", "selection_tv_mean_mixed",
            "selection_tv_mean_all_correct", "mixed_selection_tv_share", "mixed_log_rho_gap",
            "mixed_delta_correct_positive_fraction",
            *[f"stratum{k}_{x}" for k in range(3) for x in ("pools", "delta_correct")]]


def load_driver():
    spec = importlib.util.spec_from_file_location("review_task_alignment_under_test", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_audit(root):
    files = sorted((root / "runs/certificates/gsm8k").rglob("batch-*.json"))
    audit = [dict(path=str(p.relative_to(root)), sha256=_sha(p)) for p in files]
    (root / "results/certificates/gsm8k/record-audit.json").write_text(json.dumps(audit))


def make_fake_root(tmp, prompts=3, weights=(0.5,), seed=0, pure=False):
    """Synthetic cohort laid out like the real one; returns the ground-truth candidate arrays."""
    root = Path(tmp)
    rng = np.random.default_rng([20261106, 7, seed])
    reps, groups = 4, 2
    G = reps * groups
    config = dict(task="gsm8k", prompts="data/certificates/gsm8k/prompts.jsonl",
                  prompt_count=prompts, weights=list(weights), cap=CAP, replications=reps,
                  groups_per_replication=groups, n_max=16, seed=20260919)
    for d in ["experiments/certificates", "data/certificates/gsm8k", "results/certificates/gsm8k",
              "results/output-evaluation/gsm8k"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "experiments/certificates/gsm8k.json").write_text(json.dumps(config))
    plist = [dict(prompt_id=f"gsm8k-test-{i:05d}", answer=f"Some steps.\n#### {10 + i}")
             for i in range(prompts)]
    (root / config["prompts"]).write_text("".join(json.dumps(p) + "\n" for p in plist))
    shape = (len(weights), prompts, G, 17)
    truth = {k: np.zeros(shape, dtype=float) for k in
             ["log_rho", "correct", "length", "short256", "invalid", "cap_terminated"]}
    gm = np.zeros((*shape[:3], len(replay.BUDGETS), len(replay.METHODS), len(replay.METRICS)))
    sel = np.zeros((*shape[:3], len(replay.BUDGETS), 3), dtype=np.uint8)
    diag = np.zeros((*shape[:3], len(replay.BUDGETS), 2))
    for wi, w in enumerate(weights):
        for pi, p in enumerate(plist):
            gold = 10 + pi
            rows = []
            for gi in range(G):
                kind = rng.choice([0, 2]) if pure else rng.choice([0, 1, 1, 2])
                group = []
                for n in range(17):
                    ok = kind == 2 or (kind == 1 and rng.random() < 0.5)
                    if ok:
                        text = f"Reasoning {n}.\n#### {gold}"
                    elif rng.random() < 0.3:
                        text = "I could not finish."
                    else:
                        text = f"Reasoning {n}.\n#### {gold + 1}"
                    capped = rng.random() < 0.05
                    length = CAP if capped else int(rng.integers(20, 600))
                    tokens = [int(t) for t in rng.integers(0, 50000, size=length)]
                    term = "cap" if capped else "eos"
                    m = rewards(text, p["answer"], tokens, CAP, term)
                    key = f"ns:{w}:{p['prompt_id']}:{gi // groups}:{gi % groups}"
                    group.append(dict(prompt_id=p["prompt_id"], replication=gi // groups,
                                      block=gi % groups, proposal=n, rollout_id=f"{key}:{n}",
                                      text=text, token_ids=tokens, termination=term, metrics=m,
                                      log_rho=float(rng.normal(scale=2.0)),
                                      acceptance_uniform=None if n == 0 else float(rng.random())))
                    for k, v in [("log_rho", group[-1]["log_rho"]), ("correct", m["correct"]),
                                 ("length", m["length"]), ("short256", m["short256"]),
                                 ("invalid", m["invalid"]), ("cap_terminated", m["cap_terminated"])]:
                        truth[k][wi, pi, gi, n] = v
                gm[wi, pi, gi], sel[wi, pi, gi], diag[wi, pi, gi] = replay.replay_group(
                    group, p["answer"], CAP, group[0]["rollout_id"])
                rows += group
            folder = root / "runs/certificates/gsm8k" / f"w{w:g}" / p["prompt_id"]
            folder.mkdir(parents=True)
            order = rng.permutation(len(rows))
            half = len(rows) // 2
            for b, idx in enumerate([order[:half], order[half:]]):
                (folder / f"batch-{b:04d}.json").write_text(json.dumps([rows[i] for i in idx]))
    _write_audit(root)
    ids = np.array([p["prompt_id"] for p in plist])
    np.savez_compressed(root / "results/certificates/gsm8k/certificate-cache.npz",
                        log_rho=truth["log_rho"], prompt_ids=ids, weights=np.array(weights))
    np.savez_compressed(root / "results/output-evaluation/gsm8k/replay-cache.npz",
                        group_metrics=gm, per_prompt=gm.mean(axis=2), selected_indices=sel,
                        diagnostics=diag, prompt_ids=ids, weights=np.array(weights),
                        budgets=np.array(replay.BUDGETS), methods=np.array(replay.METHODS),
                        metrics=np.array(replay.METRICS))
    return truth


def _run_main(d, argv):
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        code = d.main(argv)
    return code, err.getvalue()


def _replay_cache(root):
    with np.load(Path(root) / "results/output-evaluation/gsm8k/replay-cache.npz") as z:
        return {k: z[k] for k in z.files}


class TaskAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load_driver()

    def test_extract_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth = make_fake_root(tmp, prompts=3, weights=(0.25, 0.5), seed=1)
            c = self.d.extract_candidates(Path(tmp))
            for k in ["log_rho", "correct", "length", "short256", "invalid", "cap_terminated"]:
                self.assertEqual(c[k].shape, (2, 3, 8, 17), k)
                np.testing.assert_array_equal(np.asarray(c[k], dtype=float), truth[k], err_msg=k)
            np.testing.assert_array_equal(c["prompt_ids"], [f"gsm8k-test-{i:05d}" for i in range(3)])
            np.testing.assert_array_equal(c["weights"], [0.25, 0.5])

    def test_missing_file_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=2, seed=2)
            next((Path(tmp) / "runs/certificates/gsm8k").rglob("batch-0001.json")).unlink()
            code, out = _run_main(self.d, ["--root", tmp])
            self.assertEqual(code, 2)
            self.assertFalse((Path(tmp) / OUT_REL).exists())
            self.assertFalse((Path(tmp) / "paper-decoding").exists())
            self.assertIn(str(Path(tmp) / "runs/certificates/gsm8k"), out)
            self.assertIn("1 of 4 audited", out)
            self.assertIn("restored first", out)
            with self.assertRaisesRegex(ValueError, "batch-0001.json"):
                self.d.extract_candidates(Path(tmp))

    def test_absent_records_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=2, seed=3)
            for p in sorted((Path(tmp) / "runs").rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
            code, out = _run_main(self.d, ["--root", tmp])
            self.assertEqual(code, 2)
            self.assertIn("4 of 4 audited", out)
            self.assertFalse((Path(tmp) / "paper-decoding").exists())

    def test_hash_mismatch_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=2, seed=4)
            path = next((Path(tmp) / "runs/certificates/gsm8k").rglob("batch-0000.json"))
            raw = bytearray(path.read_bytes())
            raw[-2] = ord(" ")
            path.write_bytes(bytes(raw))
            rel = str(path.relative_to(tmp))
            with self.assertRaisesRegex(ValueError, rel):
                self.d.extract_candidates(Path(tmp))
            code, _ = _run_main(self.d, ["--root", tmp])
            self.assertEqual(code, 1)
            self.assertFalse((Path(tmp) / "paper-decoding").exists())

    def test_integrity_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fake_root(tmp, prompts=2, seed=5)
            path = next((root / "runs/certificates/gsm8k").rglob("batch-0000.json"))
            original = path.read_text()
            rows = json.loads(original)
            rows[0]["metrics"]["correct"] = 1 - rows[0]["metrics"]["correct"]
            path.write_text(json.dumps(rows))
            _write_audit(root)
            with self.assertRaisesRegex(ValueError, str(path.relative_to(root))):
                self.d.extract_candidates(root)
            path.write_text(original)
            _write_audit(root)
            extra = path.with_name("batch-0009.json")
            extra.write_text("[]")
            with self.assertRaisesRegex(ValueError, str(extra.relative_to(root))):
                self.d.extract_candidates(root)
            extra.unlink()
            cache = root / "results/certificates/gsm8k/certificate-cache.npz"
            with np.load(cache) as z:
                data = {k: z[k] for k in z.files}
            data["log_rho"][0, 1, 3, 5] += 1e-9
            np.savez_compressed(cache, **data)
            with self.assertRaisesRegex(ValueError, "certificate-cache.npz"):
                self.d.extract_candidates(root)

    def test_pool_grid_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fake_root(tmp, prompts=2, seed=10)
            path = root / "runs/certificates/gsm8k/w0.5/gsm8k-test-00001/batch-0000.json"
            original = json.loads(path.read_text())
            for rows in (original + original[:1], original[1:]):
                path.write_text(json.dumps(rows))
                _write_audit(root)
                with self.assertRaisesRegex(ValueError, "pool: .*gsm8k-test-00001"):
                    self.d.extract_candidates(root)

    def test_consistency_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=3, weights=(0.25, 0.5), seed=6)
            c = self.d.extract_candidates(Path(tmp))
            cache = _replay_cache(tmp)
            report = self.d.consistency_checks(c, cache, bootstrap=500)
            rows = report["sampled_minus_integrated_mh_accuracy"]
            self.assertEqual([(r["weight"], r["M"]) for r in rows],
                             [(w, m) for w in (0.25, 0.5) for m in (2, 3, 5, 9, 17)])
            for r in rows:
                self.assertLessEqual(r["lo"], r["mean"])
                self.assertLessEqual(r["mean"], r["hi"])
            bad = dict(c)
            bad["log_rho"] = c["log_rho"].copy()
            bad["log_rho"][1, 2, 4, 1] += 0.5
            with self.assertRaisesRegex(ValueError, "SIR"):
                self.d.consistency_checks(bad, cache, bootstrap=500)
            sir_length = (0, 0, 0, 4, replay.METHODS.index("sir"), 1)
            saved = cache["group_metrics"][sir_length]
            cache["group_metrics"][sir_length] = saved + 0.5e-12 * saved
            self.d.consistency_checks(c, cache, bootstrap=50)
            cache["group_metrics"][sir_length] = saved + 2e-12 * saved
            with self.assertRaisesRegex(ValueError, "SIR length"):
                self.d.consistency_checks(c, cache, bootstrap=50)
            cache["group_metrics"][sir_length] = saved
            cache["group_metrics"][0, 0, 0, 4, replay.METHODS.index("mh"), 1] += 1.0
            with self.assertRaisesRegex(ValueError, "MH"):
                self.d.consistency_checks(c, cache, bootstrap=500)

    def test_analysis_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=3, weights=(0.25, 0.5), seed=7)
            c = self.d.extract_candidates(Path(tmp))
            rows = self.d.analyse(c, bootstrap=500)
            self.assertEqual(len(rows), 2 * 5)
            for r in rows:
                for k in ROW_KEYS:
                    self.assertIn(k, r)
                self.assertLessEqual(r["delta_correct_lo"], r["delta_correct_hi"])
                self.assertEqual(sum(r[f"stratum{k}_pools"] for k in range(3)), 3 * 8)
            wi, M = 1, 5
            row = next(r for r in rows if r["weight"] == 0.5 and r["M"] == M)
            log_rho = c["log_rho"][wi, :, :, :M].reshape(-1, M)
            correct = c["correct"][wi, :, :, :M].reshape(-1, M).astype(float)
            length = c["length"][wi, :, :, :M].reshape(-1, M).astype(float)
            shift = pool_shifts(log_rho, {"correct": correct, "length": length})
            for name in ("correct", "length"):
                per_prompt = np.array([shift[name][p * 8:(p + 1) * 8].mean() for p in range(3)])
                self.assertAlmostEqual(row[f"delta_{name}"], per_prompt.mean(), places=12)
                boot = replay.bootstrap_means(per_prompt, 500, rng_seed=20261106)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                self.assertAlmostEqual(row[f"delta_{name}_lo"], lo, places=12)
                self.assertAlmostEqual(row[f"delta_{name}_hi"], hi, places=12)
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=3, weights=(0.5,), seed=8, pure=True)
            rows = self.d.analyse(self.d.extract_candidates(Path(tmp)), bootstrap=500)
            self.assertEqual(len(rows), 5)
            for r in rows:
                self.assertEqual(r["delta_correct"], 0.0)
                self.assertEqual(r["delta_correct_lo"], 0.0)
                self.assertEqual(r["delta_correct_hi"], 0.0)
                self.assertEqual(r["mixed_fraction"], 0.0)
                self.assertTrue(np.isnan(r["selection_tv_mean_mixed"]))

    def test_empty_strata_reported(self):
        rng = np.random.default_rng([20261106, 7, 99])
        shape = (1, 4, 8, 17)
        correct = rng.random(shape) < 0.5
        c = dict(log_rho=rng.normal(size=shape), correct=correct, length=np.full(shape, 100),
                 short256=np.ones(shape, bool), invalid=~correct,
                 cap_terminated=np.zeros(shape, bool), prompt_ids=np.array(list("abcd")),
                 weights=np.array([0.5]))
        c["log_rho"][0, 2, 5] = 0.37
        for r in self.d.analyse(c, bootstrap=200):
            self.assertEqual(r["pools_equal_log_weight"], 1)
            self.assertEqual([r[f"stratum{k}_pools"] for k in range(3)], [0, 0, 32])
            self.assertTrue(np.isnan(r["stratum0_delta_correct"]))
            self.assertTrue(np.isnan(r["stratum1_delta_correct"]))
            self.assertFalse(np.isnan(r["stratum2_delta_correct"]))
            self.assertEqual(r["delta_length"], 0.0)

    def test_main_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fake_root(tmp, prompts=3, weights=(0.25, 0.5), seed=9)
            code, _ = _run_main(self.d, ["--root", tmp, "--bootstrap", "300"])
            self.assertEqual(code, 0)
            out = Path(tmp) / OUT_REL
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             sorted(["candidate-cache.npz", "provenance.json", "alignment.csv",
                                     "summary.json", "REPORT.md"]))
            script_sha = _sha(DRIVER)
            for name in ["provenance.json", "summary.json"]:
                doc = json.loads((out / name).read_text())
                self.assertEqual(doc["script_sha256"], script_sha)
                inputs = doc["input_sha256"]
                self.assertEqual(inputs["results/certificates/gsm8k/certificate-cache.npz"],
                                 _sha(Path(tmp) / "results/certificates/gsm8k/certificate-cache.npz"))
                self.assertFalse([k for k in inputs if k.startswith("runs/")])
            provenance = json.loads((out / "provenance.json").read_text())
            raw = provenance["raw_record_sha256"]
            self.assertEqual(len(raw), 12)
            self.assertTrue(all(k.startswith("runs/") for k in raw))
            self.assertEqual(provenance["arguments"]["argv"], ["--root", tmp, "--bootstrap", "300"])
            self.assertEqual(provenance["arguments"]["bootstrap"], 300)
            summary = json.loads((out / "summary.json").read_text())
            self.assertNotIn("raw_record_sha256", summary)
            self.assertEqual(summary["provenance_sha256"], _sha(out / "provenance.json"))
            self.assertIn("pools_equal_log_weight", summary["rows"][0])
            self.assertEqual(len(summary["rows"]), 10)
            self.assertEqual(len((out / "alignment.csv").read_text().splitlines()), 11)
            report = (out / "REPORT.md").read_text()
            self.assertIn("not marginal TV, target KL, or an attainable gain", report)
            self.assertIn("exploratory", report)
            self.assertIn("existing test set", report)
            self.assertIn("integrates out both selection rules", report)
            self.assertIn("integrated MH = SIR = uniform", report)
            self.assertIn("a^MH is the order-averaged (priority) MH selection law, which equals "
                          "proposal-initialised MH's marginal law for iid pools but is not its "
                          "conditional law for one fixed candidate order", report)
            self.assertNotIn("exact MH selection law", report)
            self.assertIn("10 pointwise 95% intervals; about one exclusion is expected by chance",
                          report)
            self.assertIn("`correct_and_short256` (exploratory endpoint)", report)
            self.assertIn("Δ correct∧short256, exploratory [95% CI]", report)
            self.assertIn("can improve precision; it cannot turn a small true gain into a large gain",
                          report)
            self.assertEqual(summary["labels"]["correct_and_short256"], "exploratory")
            with np.load(out / "candidate-cache.npz") as z:
                self.assertEqual(z["log_rho"].shape, (2, 3, 8, 17))


if __name__ == "__main__":
    unittest.main()
