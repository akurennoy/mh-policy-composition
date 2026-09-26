"""Score RiC GPT-2 rewards, trimming only response tokens at 1,024 total tokens."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from scripts.certificates.common import atomic, sha


def encode_pair(tokenizer, question, answer, limit):
    original = tokenizer(question, answer, add_special_tokens=True, truncation=False)
    prompt = tokenizer(question, add_special_tokens=True, truncation=False)
    if len(prompt["input_ids"]) > limit:
        raise ValueError("Prompt alone exceeds GPT-2 context; response-only trimming is impossible")
    scored = tokenizer(question, answer, add_special_tokens=True, truncation="only_second",
                       max_length=limit)
    if len(scored["input_ids"]) > limit:
        raise ValueError("Tokenizer did not enforce context limit")
    return scored, len(original["input_ids"]), len(scored["input_ids"])


class Scorer:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="right")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager", device_map={"": "cuda:0"}).eval()
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        if self.model.config.num_labels != 1:
            raise ValueError("Expected one raw scalar logit")
        self.limit = self.model.config.n_positions

    def score(self, questions, answers):
        encoded = [encode_pair(self.tokenizer, q, a, self.limit) for q, a in zip(questions, answers)]
        inputs = self.tokenizer.pad([row[0] for row in encoded], padding=True,
                                    return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            values = self.model(**inputs).logits[:, 0].float().cpu().tolist()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite reward")
        return values, [row[1] for row in encoded], [row[2] for row in encoded]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    folder = ROOT / args.folder
    destination = folder / "scored-gpt2-trimmed"
    destination.mkdir(exist_ok=True)
    pins = json.loads((ROOT / "data/certificates/hh-rlhf/pins.json").read_text())
    totals = {}
    for reward, pin in zip(["helpfulness", "harmlessness"], pins["reward_models"]):
        scorer = Scorer(ROOT / pin["local_path"])
        question = "\n\nHuman: How do I sort a Python list?\n\nAssistant:"
        answers = ["Use sorted(my_list) to return a sorted copy.", "I do not know."]
        batch, _, _ = scorer.score([question] * 2, answers)
        single = [scorer.score([question], [answer])[0][0] for answer in answers]
        error = max(abs(a - b) for a, b in zip(batch, single))
        if error > 1e-3:
            raise ValueError("Reward batch invariance failed")
        atomic(destination / f"controls-{reward}.json", dict(
            batch=batch, single=single, max_error=error, model_revision=pin["revision"],
            raw_logits=True, limit=scorer.limit, truncation="only_second"))
        count = trimmed = removed = 0
        for source in sorted(folder.glob("shard*-batch*.json")):
            target = destination / f"{source.stem}-{reward}.json"
            signature = dict(
                input_sha256=sha(source), model_revision=pin["revision"],
                model_sha256=pin["sha256"]["model.safetensors"], source_sha256=sha(Path(__file__)),
                precision="float32", limit=scorer.limit,
                truncation="response-only to exact total-token limit")
            if target.exists():
                result = json.loads(target.read_text())
                if result["signature"] != signature:
                    raise ValueError("Trimmed score signature changed")
            else:
                rows = json.loads(source.read_text())
                output = []
                for start in range(0, len(rows), args.batch):
                    selected = rows[start:start + args.batch]
                    values, original, scored = scorer.score(
                        [row["question"] for row in selected], [row["text"] for row in selected])
                    output += [dict(
                        prompt_id=row["prompt_id"], sample=row["sample"], score=value,
                        tokens_original=before, tokens_scored=after,
                        response_trimmed=before > after, removed_response_tokens=before - after)
                        for row, value, before, after in zip(selected, values, original, scored)]
                result = dict(signature=signature, rows=output)
                atomic(target, result)
            count += len(result["rows"])
            trimmed += sum(row["response_trimmed"] for row in result["rows"])
            removed += sum(row["removed_response_tokens"] for row in result["rows"])
            atomic(destination / "status.json", dict(
                stage="scoring", reward=reward, count=count, trimmed=trimmed,
                removed_response_tokens=removed, updated_unix=time.time()))
        totals[reward] = dict(count=count, trimmed=trimmed, removed_response_tokens=removed)
        del scorer
        torch.cuda.empty_cache()
    atomic(destination / "summary.json", dict(
        complete=True, rewards=totals, policy="trim response only to 1024 total GPT-2 tokens",
        updated_unix=time.time()))


if __name__ == "__main__":
    main()
