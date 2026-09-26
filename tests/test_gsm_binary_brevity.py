import json
from pathlib import Path
import tempfile
import unittest

from harness.gsm_rewards import rewards
from scripts.llm_regularised_train import preferences


class BinaryBrevityTests(unittest.TestCase):
    def test_boundary_and_independence_from_correctness(self):
        for length, expected in [(0, 1), (255, 1), (256, 0), (257, 0), (1024, 0)]:
            for text in ['', '#### 2', '#### 3']:
                metric = rewards(text, '#### 2', [1]*length, 1024, 'cap' if length == 1024 else 'eos')
                self.assertEqual(metric['short256'], expected)

    def test_only_cross_threshold_pairs_are_used(self):
        root = Path(__file__).resolve().parents[1]
        prompt = json.loads((root/'data/llm-regularised/specialist-training.jsonl').read_text().splitlines()[0])['prompt_id']
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            records = [dict(prompt_id=prompt, sample=i, token_ids=[1]*length, metrics={})
                       for i, length in enumerate([20, 255, 256, 900])]
            (folder/'shard-00.jsonl').write_text('\n'.join(map(json.dumps, records)))
            pairs, counts = preferences(folder, 'short256', 17, 100)
            self.assertEqual(counts['informative_pairs'], 4)
            self.assertEqual({(a['sample'], b['sample']) for a, b in pairs}, {(0,2),(0,3),(1,2),(1,3)})

    def test_128_boundary_and_ties(self):
        root = Path(__file__).resolve().parents[1]
        prompt = json.loads((root/'data/llm-regularised/specialist-training.jsonl').read_text().splitlines()[0])['prompt_id']
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rows=[dict(prompt_id=prompt,sample=i,token_ids=[1]*n,metrics={}) for i,n in enumerate([20,127,128,900])]
            (folder/'shard-00.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            pairs,counts=preferences(folder,'short128',17,100)
            self.assertEqual(counts['informative_pairs'],4)
            self.assertEqual({(a['sample'],b['sample']) for a,b in pairs},{(0,2),(0,3),(1,2),(1,3)})


if __name__ == '__main__':
    unittest.main()
