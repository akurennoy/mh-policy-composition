import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_math.feasibility import apply_cap, choose_cap
from scripts.q1_math.manifest import changed_sources, write_once
from scripts.q1_math.records import graded_text, load_weight
from tests.q1_math_fixtures import READOUT, make_tree


class CapRuleTest(unittest.TestCase):
    def test_branches(self):
        short = np.full(100, 300)
        self.assertEqual(choose_cap(short, np.zeros(100), 2048)['cap'], 1024)
        five = short.copy(); five[:5] = 1500
        self.assertEqual(choose_cap(five, np.zeros(100), 2048)['cap'], 1024)
        six = short.copy(); six[:6] = 1500
        self.assertEqual(choose_cap(six, np.zeros(100), 2048)['cap'], 2048)
        capped = np.zeros(100); capped[:6] = 1; six[:6] = 2048
        choice = choose_cap(six, capped, 2048)
        self.assertEqual((choice['cap'], choice['batch']), (4096, 32))
        self.assertEqual(choose_cap(np.array([1024]), np.array([0]), 2048)['cap'], 1024)

    def test_rejects_wrong_feasibility_cap_or_shapes(self):
        with self.assertRaises(ValueError):
            choose_cap(np.array([1]), np.array([0]), 1024)
        with self.assertRaises(ValueError):
            choose_cap(np.array([]), np.array([]), 2048)

    def test_apply_cap_sets_once_and_refuses_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'main.json'
            path.write_text(json.dumps(dict(status='draft', cap=None, batch=64)))
            apply_cap(path, dict(cap=2048, batch=64))
            self.assertEqual(json.loads(path.read_text())['status'], 'ready')
            apply_cap(path, dict(cap=2048, batch=64))
            with self.assertRaises(ValueError):
                apply_cap(path, dict(cap=1024, batch=64))


class FeasibilityMainTest(unittest.TestCase):
    def setup_root(self, d, **tree):
        from scripts.q1_math.feasibility import MAIN
        from scripts.q1_math.manifest import FEASIBILITY_GATE, PATH
        root = Path(d)
        make_tree(root, problems=2, proposals=8, cap=2048, **tree)
        (root / MAIN).parent.mkdir(parents=True)
        (root / MAIN).write_text(json.dumps(dict(status='draft', cap=None, batch=64)))
        (root / PATH).write_text(json.dumps(dict(source_sha256={}, feasibility_gate=FEASIBILITY_GATE)))
        return root

    def test_refuses_without_a_frozen_manifest(self):
        from scripts.q1_math.feasibility import main
        from scripts.q1_math.manifest import PATH
        with tempfile.TemporaryDirectory() as d:
            (self.setup_root(d) / PATH).unlink()
            with self.assertRaises(FileNotFoundError):
                main(['--config', 'config.json', '--root', d])

    def test_invalid_answer_gate_withholds_the_main_screen(self):
        from scripts.q1_math.feasibility import MAIN, main
        with tempfile.TemporaryDirectory() as d:
            root = self.setup_root(d, invalid=lambda w, i, j, r: j < 3)
            self.assertEqual(main(['--config', 'config.json', '--root', d]), 3)
            self.assertEqual(json.loads((root / MAIN).read_text())['status'], 'draft')

    def test_end_to_end_sets_main_cap_and_exits_2_when_missing(self):
        from scripts.q1_math.feasibility import MAIN, OUT, main
        with tempfile.TemporaryDirectory() as d:
            root = self.setup_root(d, length=lambda w, i, j, r: 1500 if j == 0 else 200)
            self.assertEqual(main(['--config', 'config.json', '--root', d]), 0)
            self.assertEqual(json.loads((root / MAIN).read_text())['cap'], 2048)
            report = json.loads((root / OUT / 'feasibility.json').read_text())
            self.assertAlmostEqual(report['cap_rule']['truncated_at_1024'], 0.125)
            for f in (root / 'runs/certificates/synthetic-q1/w0.5').glob('*/batch-0000.json'):
                f.unlink()
            self.assertEqual(main(['--config', 'config.json', '--root', d]), 2)

    def test_config_names_its_manifest_main_and_report(self):
        from scripts.q1_math.feasibility import MAIN, OUT, main
        from scripts.q1_math.manifest import FEASIBILITY_GATE
        with tempfile.TemporaryDirectory() as d:
            root = self.setup_root(d)
            config = json.loads((root / 'config.json').read_text())
            config.update(manifest='v2/manifest.json', main='v2/main.json', report='v2/report')
            (root / 'config.json').write_text(json.dumps(config))
            (root / 'v2').mkdir()
            (root / 'v2/main.json').write_text(json.dumps(dict(status='draft', cap=None, batch=64)))
            (root / 'v2/manifest.json').write_text(json.dumps(dict(source_sha256={}, feasibility_gate=FEASIBILITY_GATE)))
            self.assertEqual(main(['--config', 'config.json', '--root', d]), 0)
            self.assertEqual(json.loads((root / 'v2/main.json').read_text())['status'], 'ready')
            self.assertEqual(json.loads((root / MAIN).read_text())['status'], 'draft')
            self.assertTrue((root / 'v2/report/feasibility.json').exists())
            self.assertFalse((root / OUT).exists())

    def test_readout_records_report_body_and_readout_markers(self):
        from scripts.q1_math.feasibility import OUT, main
        with tempfile.TemporaryDirectory() as d:
            root = self.setup_root(d, readout=READOUT, invalid=lambda w, i, j, r: j == 0)
            self.assertEqual(main(['--config', 'config.json', '--root', d]), 0)
            report = json.loads((root / OUT / 'feasibility.json').read_text())
            self.assertEqual(report['readout'], READOUT)
            for v in report['per_weight'].values():
                self.assertEqual(v['body_boxed_marker'], 0.0)
                self.assertEqual(v['boxed_marker'], 0.875)
                self.assertEqual(v['readout_cap_terminated'], 0.125)
                self.assertEqual(v['invalid'], 0.125)


class ManifestTest(unittest.TestCase):
    def test_write_once_refuses_changes_and_check_reports_drift(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'a.py').write_text('x = 1\n')
            frozen = dict(source_sha256={'a.py': __import__('hashlib').sha256(b'x = 1\n').hexdigest()})
            write_once(root / 'm.json', frozen)
            write_once(root / 'm.json', frozen)
            with self.assertRaises(ValueError):
                write_once(root / 'm.json', dict(other=1))
            self.assertEqual(changed_sources(root, frozen), [])
            (root / 'a.py').write_text('x = 2\n')
            self.assertEqual(changed_sources(root, frozen), ['a.py'])


class RecordsTest(unittest.TestCase):
    def test_load_grades_and_verifies(self):
        with tempfile.TemporaryDirectory() as d:
            config = make_tree(d, problems=3, proposals=8, cap=64,
                               correct=lambda w, i, j, r: j % 2, length=lambda w, i, j, r: 10 * j)
            data = load_weight(d, config, 0.5)
            self.assertEqual(data['correct'].shape, (3, 8))
            np.testing.assert_array_equal(data['correct'][0], [0, 1] * 4)
            self.assertEqual(data['cap'][0].tolist(), [0] * 7 + [1])
            self.assertTrue(data['boxed'].all())

    def test_readout_records_are_graded_from_the_readout(self):
        with tempfile.TemporaryDirectory() as d:
            config = make_tree(d, problems=2, proposals=8, cap=64, readout=READOUT,
                               correct=lambda w, i, j, r: j % 2, length=lambda w, i, j, r: 10 * j,
                               invalid=lambda w, i, j, r: j == 7)
            data = load_weight(d, config, 0.5)
            np.testing.assert_array_equal(data['correct'][0], [0, 1] * 3 + [0, 0])
            np.testing.assert_array_equal(data['invalid'][0], [0] * 7 + [1])
            np.testing.assert_array_equal(data['boxed'][0], [1] * 7 + [0])
            np.testing.assert_array_equal(data['body_boxed'], 0)
            np.testing.assert_array_equal(data['readout_cap'][0], [0] * 7 + [1])
            # Lengths are capped at 64, so proposal 7 is a cap-terminated body with an unterminated readout.
            np.testing.assert_array_equal(data['steps'][0], [10 * j + 3 + 3 for j in range(7)] + [64 + 3 + 48])
            np.testing.assert_array_equal(data['length'][0], [10 * j for j in range(7)] + [64])
            np.testing.assert_array_equal(data['cap'][0], [0] * 7 + [1])
            self.assertEqual(data['charged_policy_evaluations'], 2 * 2 * 8 * (64 + 3 + 48))

    def test_graded_text_refuses_mismatched_designs(self):
        row = dict(text='body', readout=dict(suffix=READOUT['suffix'], cap=48, token_ids=[1], text='7}$',
                                              termination='eos', suffix_token_ids=[1, 2]))
        self.assertEqual(graded_text(row, READOUT), 'body' + READOUT['suffix'] + '7}$')
        self.assertEqual(graded_text(dict(text='body'), None), 'body')
        with self.assertRaises(ValueError):
            graded_text(row, None)
        with self.assertRaises(ValueError):
            graded_text(dict(text='body'), READOUT)
        with self.assertRaises(ValueError):
            graded_text(row, {**READOUT, 'cap': 32})
        with self.assertRaises(ValueError):
            graded_text(row, {**READOUT, 'suffix': '\n#### '})
        with self.assertRaises(ValueError):
            graded_text({**row, 'readout': {**row['readout'], 'token_ids': []}}, READOUT)

    def test_refuses_missing_proposal_and_identity_violation(self):
        with tempfile.TemporaryDirectory() as d:
            config = make_tree(d, problems=2, proposals=4)
            path = Path(d) / 'runs/certificates/synthetic-q1/w0.5/math-train-x-00000/batch-0000.json'
            rows = json.loads(path.read_text())
            path.write_text(json.dumps(rows[:3]))
            with self.assertRaises(ValueError):
                load_weight(d, config, 0.5)
            rows[0]['log_q'] += 1e-3
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                load_weight(d, config, 0.5)


if __name__ == '__main__':
    unittest.main()
