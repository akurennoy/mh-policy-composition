import argparse
import hashlib
import json
import os

import numpy as np

from .mod_decode import MODDecoder


def config_fingerprint(cfg):
    return hashlib.sha256(
        json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def load_prompts(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(
        description="Preemption-safe MOD rollout generation. Output is one "
        "JSONL shard per prompt group, written atomically; rerunning with "
        "--out pointing at a partial run resumes after the last complete "
        "shard.")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--prompts", required=True,
                    help="JSONL with fields: id, text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-rollouts", type=int, default=9,
                    help="iid MOD rollouts per prompt (n_max+1)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-total-tokens", type=int, default=None,
                    help="cap prompt+generation length (paper-style "
                         "max_length); per-prompt max_new becomes "
                         "min(max_new_tokens, cap - prompt_len)")
    ap.add_argument("--shard-size", type=int, default=16,
                    help="prompts per shard; preemption loses at most one shard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-greedy", action="store_true",
                    help="skip the extra greedy rollout per prompt")
    ap.add_argument("--proposal-temperature", type=float, default=1.0,
                    help="sample from softmax(s/tau); breaks the MH "
                         "identity (Q5 baseline only)")
    ap.add_argument("--ban-eos", action="store_true",
                    help="CONTROLLED-LENGTH mode: remove EOS from the "
                         "vocabulary, so every rollout is exactly "
                         "--max-new-tokens long. Each pi_i is renormalised "
                         "over the EOS-free support and log z is taken there "
                         "too, so ptilde = q * rho still holds exactly -- for "
                         "the product target RESTRICTED to that support, "
                         "which is a different target from the unrestricted "
                         "one. Use with no --max-total-tokens so the length "
                         "is common across prompts as well as arms.")
    ap.add_argument("--rollout-chunk", type=int, default=None,
                    help="generate --num-rollouts in batches of this size. "
                         "Needed for large pools: the rollout axis IS the "
                         "batch axis, so R=1024 x 200 tokens of KV for M "
                         "models does not fit. Proposals are iid, so "
                         "chunking is exact -- it only changes how many "
                         "draws each generate() call makes.")
    args = ap.parse_args()
    chunk = args.rollout_chunk or args.num_rollouts

    cfg = dict(models=args.models, weights=args.weights,
               num_rollouts=args.num_rollouts,
               max_new_tokens=args.max_new_tokens,
               max_total_tokens=args.max_total_tokens,
               shard_size=args.shard_size, seed=args.seed,
               greedy=not args.no_greedy)
    if args.ban_eos:
        cfg["ban_eos"] = True
    if args.proposal_temperature != 1.0:
        cfg["proposal_temperature"] = args.proposal_temperature
    if chunk != args.num_rollouts:
        # recorded because it changes the order in which the rng is consumed,
        # so a resume with a different chunk would not continue the same pool
        cfg["rollout_chunk"] = chunk
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            existing = json.load(f)
        assert existing["fingerprint"] == config_fingerprint(cfg), (
            "output dir was produced with a different config; "
            "use a fresh --out")
    else:
        with open(manifest_path, "w") as f:
            json.dump(dict(fingerprint=config_fingerprint(cfg), **cfg), f,
                      indent=2)

    prompts = load_prompts(args.prompts)
    shards = [prompts[i:i + args.shard_size]
              for i in range(0, len(prompts), args.shard_size)]
    todo = [i for i in range(len(shards))
            if not os.path.exists(os.path.join(args.out, f"shard-{i:05d}.jsonl"))]
    print(f"{len(shards)} shards total, {len(shards) - len(todo)} done, "
          f"{len(todo)} to run")
    if not todo:
        return

    dec = MODDecoder(args.models, args.weights, device=args.device,
                     proposal_temperature=args.proposal_temperature)
    if args.ban_eos:
        import torch
        assert dec.eos_id is not None, "--ban-eos needs a tokenizer EOS id"
        keep = [i for i in range(dec.common_vocab) if i != dec.eos_id]
        dec.allowed = torch.tensor(keep, dtype=torch.long, device=dec.device)
        print(f"--ban-eos: sampling over {len(keep)} of {dec.common_vocab} "
              f"tokens; every rollout will be exactly "
              f"{args.max_new_tokens} tokens")
    for si in todo:
        rng = np.random.default_rng([args.seed, si])
        path = os.path.join(args.out, f"shard-{si:05d}.jsonl")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for rec in shards[si]:
                ids = dec.tokenizer(rec["text"]).input_ids
                mnt = args.max_new_tokens
                if args.max_total_tokens is not None:
                    # the length cap is charged on the USER's prompt, not on
                    # a prompt-conditioned method's steering suffix: that
                    # suffix costs 45 tokens, so charging it would cut the
                    # median generation room from 168 to 123 and buy the
                    # method shorter answers than every series it is
                    # plotted against. `score_text` absent => unchanged.
                    plen = len(dec.tokenizer(rec["score_text"]).input_ids) \
                        if "score_text" in rec else len(ids)
                    mnt = max(1, min(mnt, args.max_total_tokens - plen))
                roll = None
                done = 0
                while done < args.num_rollouts:
                    b = min(chunk, args.num_rollouts - done)
                    part = dec.generate(ids, b, mnt, rng=rng)
                    if roll is None:
                        roll = part
                    else:
                        for k in roll:
                            roll[k].extend(part[k])
                    done += b
                row = dict(id=rec["id"], text=rec["text"])
                # prompt-conditioned methods steer with a suffix that the
                # reward models and pi_ref must not see; carried through so
                # downstream scoring can separate the two (no-op otherwise)
                if "score_text" in rec:
                    row["score_text"] = rec["score_text"]
                row["rollouts"] = [
                    dict(tokens=roll["tokens"][b],
                         text=dec.tokenizer.decode(roll["tokens"][b],
                                                   skip_special_tokens=True),
                         lrho=roll["lrho"][b], logq=roll["logq"][b],
                         logptilde=roll["logptilde"][b],
                         length=roll["length"][b])
                    for b in range(args.num_rollouts)]
                if not args.no_greedy:
                    g = dec.generate(ids, 1, mnt, greedy=True)
                    row["greedy"] = dict(
                        tokens=g["tokens"][0],
                        text=dec.tokenizer.decode(g["tokens"][0],
                                                  skip_special_tokens=True),
                        lrho=g["lrho"][0], length=g["length"][0])
                f.write(json.dumps(row) + "\n")
        os.replace(tmp, path)
        print(f"shard {si:05d} done ({len(shards[si])} prompts)")


if __name__ == "__main__":
    main()
