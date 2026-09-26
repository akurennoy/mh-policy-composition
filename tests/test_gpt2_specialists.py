import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.certificates.common import sha
from scripts.hh_rlhf import gpt2_specialist_pipeline as pipeline


class Gpt2TradeoffTests(unittest.TestCase):
    def fixture(self, root, harmless_advantage=True):
        data = root / "data/certificates/hh-rlhf"
        data.mkdir(parents=True)
        prompt_ids = [f"p{i}" for i in range(500)]
        (data / "selection.jsonl").write_text("".join(json.dumps({"prompt_id": p}) + "\n" for p in prompt_ids))
        run, out = root / "runs", root / "results"
        out.mkdir()
        for name in pipeline.NAMES:
            folder = run / "candidates" / f"{name}-selection-cap512"
            (folder / "scored").mkdir(parents=True)
            rows = [{"prompt_id": p, "sample": s, "text": "answer", "token_ids": [1, 2]}
                    for p in prompt_ids for s in range(4)]
            source = folder / "shard0-batch000000.json"
            source.write_text(json.dumps(rows))
            for reward in pipeline.NAMES:
                if reward == "helpfulness":
                    value = 3 if name == "helpfulness" else 2
                else:
                    value = (.8 if harmless_advantage else .2) if name == "harmlessness" else .5
                scored = [{"prompt_id": row["prompt_id"], "sample": row["sample"], "score": value}
                          for row in rows]
                path = folder / "scored" / f"{source.stem}-{reward}.json"
                path.write_text(json.dumps({"signature": {"input_sha256": sha(source)}, "rows": scored}))
        return run, out

    def test_joint_own_reward_gate(self):
        for advantage in [True, False]:
            with self.subTest(advantage=advantage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                run, out = self.fixture(root, advantage)
                with patch.multiple(pipeline, ROOT=root, RUN=run, OUT=out):
                    result = pipeline.analyse("selection")
                self.assertEqual(result["passed"], advantage)

    def test_missing_score_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, out = self.fixture(root)
            path = run / "candidates/helpfulness-selection-cap512/scored/shard0-batch000000-helpfulness.json"
            value = json.loads(path.read_text())
            value["rows"].pop()
            path.write_text(json.dumps(value))
            with patch.multiple(pipeline, ROOT=root, RUN=run, OUT=out), \
                    self.assertRaisesRegex(ValueError, "Incomplete validation rewards"):
                pipeline.analyse("selection")


if __name__ == "__main__":
    unittest.main()
