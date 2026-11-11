import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import NormalDist

import numpy as np

from scripts.q1_math.manifest import DECISION_RULE, VERSIONS
from tests.q1_math_fixtures import make_tree

ROOT = Path(__file__).resolve().parents[1]


def frozen_manifest():
    # build() refuses once feasibility has fixed the cap, so use the manifest the screen was analysed with.
    return json.loads((ROOT / VERSIONS[2]['path']).read_text())
spec = importlib.util.spec_from_file_location('q1_math_analysis', ROOT / 'paper-decoding/scripts/q1_math_analysis.py')
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


def candidates(problems=30, k=64, seed=0, correct=None, log_rho=None):
    rng = np.random.default_rng(seed)
    lr = rng.normal(size=(problems, k)) * 1.5 if log_rho is None else log_rho
    c = (rng.random((problems, k)) < 0.5).astype(float) if correct is None else correct
    return dict(log_rho=lr, correct=c, length=rng.integers(10, 500, size=(problems, k)).astype(float),
                invalid=(rng.random((problems, k)) < 0.1).astype(float), cap=np.zeros((problems, k)),
                boxed=np.ones((problems, k)))


class PoolTableTest(unittest.TestCase):
    def test_m1_is_an_exact_equality_control(self):
        t = qa.pool_table(candidates(), 1)
        for name in ('net', 'B', 'P', 'N', 'D', 'd_length', 'd_invalid'):
            np.testing.assert_array_equal(t[name], 0)

    def test_pure_pools_contribute_nothing(self):
        for value in (0.0, 1.0):
            cand = candidates(correct=np.full((30, 64), value))
            t = qa.pool_table(cand, 5)
            np.testing.assert_array_equal(t['net'], 0)
            np.testing.assert_array_equal(t['B'], 0)
            self.assertTrue((t['D'] > 0).all())

    def test_bound_ordering(self):
        for M in qa.BUDGETS[1:]:
            t = qa.pool_table(candidates(seed=M), M)
            self.assertTrue(np.all(np.abs(t['net']) <= t['P'] + t['N'] + 1e-15))
            self.assertTrue(np.all(t['P'] + t['N'] <= t['B'] + 1e-12))

    def test_pool_accounting_uses_only_complete_pools(self):
        cand = candidates()
        changed = {k: v.copy() for k, v in cand.items()}
        changed['log_rho'][:, 33:] += 50
        changed['correct'][:, 33:] = 1 - changed['correct'][:, 33:]
        a, b = qa.pool_table(cand, 33), qa.pool_table(changed, 33)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])

    def test_per_problem_log_rho_shift_is_irrelevant(self):
        cand = candidates()
        shifted = {**cand, 'log_rho': cand['log_rho'] + np.arange(30)[:, None] * 7.0}
        a, b = qa.pool_table(cand, 9), qa.pool_table(shifted, 9)
        for name in a:
            np.testing.assert_allclose(a[name], b[name], atol=1e-12)

    def test_aligned_weights_favour_mh(self):
        rng = np.random.default_rng(4)
        lr = rng.normal(size=(40, 64)) * 2
        t = qa.pool_table(candidates(problems=40, correct=(lr > 0).astype(float), log_rho=lr), 5)
        self.assertGreater(t['net'].mean(), 0)
        np.testing.assert_allclose(t['mh_acc'] - t['sir_acc'], t['net'], atol=1e-12)

    def test_sampled_replay_matches_integrated_mh_for_iid_pools(self):
        cand = candidates(problems=400, seed=9)
        mh, _ = qa.sampled_replay(cand, 5, np.arange(400), 50, 1)
        diff = mh - qa.pool_table(cand, 5)['mh_acc']
        self.assertLess(abs(diff.mean()), 4 * diff.std() / np.sqrt(len(diff)))


class DecisionTest(unittest.TestCase):
    def row(self, M=5, w=0.5, net=0.0, lo=-0.01, hi=0.01, b_hi=0.05, adj=None, b=None):
        return dict(weight=w, M=M, net=net, net_lo=lo, net_lo_adj=lo if adj is None else adj, net_hi=hi, B_hi=b_hi,
                    B=b_hi * 0.8 if b is None else b)

    def test_cell_classes(self):
        self.assertEqual(qa.classify(self.row(b_hi=0.019), DECISION_RULE), 'no_opportunity')
        self.assertEqual(qa.classify(self.row(net=0.015, lo=0.005, hi=0.025), DECISION_RULE), 'nominate')
        self.assertEqual(qa.classify(self.row(net=0.015, lo=0.005, hi=0.025, adj=-0.001), DECISION_RULE),
                         'inconclusive')
        self.assertEqual(qa.classify(self.row(net=0.001, lo=-0.002, hi=0.004), DECISION_RULE), 'stop_alignment')
        self.assertEqual(qa.classify(self.row(net=0.012, lo=0.008, hi=0.016), DECISION_RULE), 'stop_alignment')
        self.assertEqual(qa.classify(self.row(net=0.008, lo=-0.002, hi=0.022), DECISION_RULE), 'inconclusive')

    def test_overall_decisions(self):
        control = self.row(M=1, b_hi=0)
        nominated = [control, self.row(net=0.015, lo=0.004, hi=0.03), self.row(M=9, net=0.02, lo=0.006, hi=0.04),
                     self.row(M=3, w=0.75, net=0.02, lo=0.006, hi=0.04)]
        self.assertEqual(qa.decide(nominated, DECISION_RULE),
                         dict(decision='replicate', configuration=dict(weight=0.75, M=3)))
        # se = 0.04/3.92; resolving below target needs 100*(1.96 se/0.012)^2 = 277.8 problems.
        unresolved = qa.decide([control, self.row(net=0.008, lo=-0.012, hi=0.028),
                                self.row(M=33, net=0.002, lo=-0.03, hi=0.034)], DECISION_RULE)
        self.assertEqual((unresolved['decision'], unresolved['cell'], unresolved['total_problems'],
                          unresolved['extra_problems']), ('resolve_uncertainty', dict(weight=0.5, M=5), 278, 178))
        self.assertEqual(len(unresolved['inconclusive_cells']), 2)
        self.assertEqual(qa.decide([control, self.row(b_hi=0.01)], DECISION_RULE),
                         dict(decision='stop', reason='opportunity'))
        self.assertEqual(qa.decide([self.row(b_hi=0.021, b=0.012, net=0.001, lo=-0.002, hi=0.004)], DECISION_RULE),
                         dict(decision='stop', reason='opportunity'))
        self.assertEqual(qa.decide([self.row(net=0.012, lo=0.008, hi=0.016)], DECISION_RULE),
                         dict(decision='stop', reason='positive_subtarget'))
        self.assertEqual(qa.decide([self.row(b_hi=0.01), self.row(net=0.0, lo=-0.002, hi=0.002)], DECISION_RULE),
                         dict(decision='stop', reason='alignment'))

    def test_required_problems_prefers_the_faster_resolution(self):
        z_adj = NormalDist().inv_cdf(1 - 0.025 / 12)
        self.assertEqual(qa.required_problems(self.row(net=0.03, lo=0.0, hi=0.06), DECISION_RULE),
                         math.ceil(100 * (z_adj * 0.06 / 3.92 / 0.03) ** 2))
        self.assertEqual(qa.required_problems(self.row(net=-0.005, lo=-0.03, hi=0.02), DECISION_RULE),
                         math.ceil(100 * (1.96 * 0.05 / 3.92 / 0.025) ** 2))


class MainTest(unittest.TestCase):
    def tree(self, d):
        config = make_tree(d, problems=24, cap=1024, log_rho=lambda w, i, j, r: r.normal() * 2,
                           correct=lambda w, i, j, r: int(r.random() < 0.6))
        config['manifest'] = 'manifest.json'
        (Path(d) / 'config.json').write_text(json.dumps(config))
        # The real frozen manifest, so its field types are exercised end to end.
        manifest = frozen_manifest()
        manifest.update(source_sha256={}, bootstrap={**manifest['bootstrap'], 'draws': 500})
        (Path(d) / 'manifest.json').write_text(json.dumps(manifest))
        return config

    def test_writes_every_output(self):
        with tempfile.TemporaryDirectory() as d:
            self.tree(d)
            self.assertEqual(qa.main(['--config', 'config.json', '--root', d, '--out', 'out']), 0)
            out = Path(d) / 'out'
            for name in ('grid.csv', 'problem-contributions.csv', 'analysis-cache.npz', 'summary.json',
                         'provenance.json', 'REPORT.md'):
                self.assertTrue((out / name).exists(), name)
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(len(summary['grid']), 14)
            self.assertIn(summary['decision']['decision'], ('replicate', 'resolve_uncertainty', 'stop'))
            self.assertEqual(len(summary['replay']), 4)
            lines = (out / 'problem-contributions.csv').read_text().splitlines()
            self.assertEqual(len(lines), 1 + 24 * 2 * 7)

    def test_readout_design_is_reported(self):
        from tests.q1_math_fixtures import READOUT
        with tempfile.TemporaryDirectory() as d:
            config = make_tree(d, problems=12, cap=1024, readout=READOUT, invalid=lambda w, i, j, r: j == 0)
            config['manifest'] = 'manifest.json'
            (Path(d) / 'config.json').write_text(json.dumps(config))
            manifest = frozen_manifest()
            manifest.update(source_sha256={}, bootstrap={**manifest['bootstrap'], 'draws': 200})
            (Path(d) / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(qa.main(['--config', 'config.json', '--root', d, '--out', 'out']), 0)
            summary = json.loads((Path(d) / 'out/summary.json').read_text())
            self.assertEqual(summary['readout'], READOUT)
            for row in summary['diagnostics']:
                self.assertEqual(row['body_boxed'], 0.0)
                self.assertAlmostEqual(row['readout_cap'], 1 / 64)
                self.assertAlmostEqual(row['invalid'], 1 / 64)
            self.assertIn('forced suffix', (Path(d) / 'out/REPORT.md').read_text())
            self.assertGreater(summary['cost']['decode_steps_including_readout']['0.5'],
                               summary['cost']['generated_body_tokens']['0.5'])

    def test_exits_2_when_records_missing_or_config_not_ready(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.tree(d)
            next((Path(d) / 'runs/certificates/synthetic-q1/w0.75').glob('*/batch-0000.json')).unlink()
            self.assertEqual(qa.main(['--config', 'config.json', '--root', d, '--out', 'out']), 2)
            (Path(d) / 'config.json').write_text(json.dumps({**config, 'status': 'draft'}))
            self.assertEqual(qa.main(['--config', 'config.json', '--root', d, '--out', 'out']), 2)
            self.assertFalse((Path(d) / 'out').exists())


if __name__ == '__main__':
    unittest.main()
