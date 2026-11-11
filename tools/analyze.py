#!/usr/bin/env python3
"""Compare an arm with its base: loop share, accuracy, tokens, with paired problem-bootstrap intervals. CPU.

  analyze.py --base BASE_RUN --arm ARM_RUN [--base-forced DIR --arm-forced DIR] --close-id ID [--out FILE]
Run directories are those written by tools/generate.py and tools/force.py. --close-id is the token id of the
end-of-thinking token of the model's tokenizer (printed by: python -c "from transformers import AutoTokenizer as T;
print(T.from_pretrained('CKPT').convert_tokens_to_ids('</think>'))").
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loopedits import stats  # noqa: E402
from loopedits.detector import detect, think_end  # noqa: E402


def load(run_dir, close_id):
    out = {"correct": {}, "looped": {}, "tokens": {}}
    for line in (Path(run_dir) / "generations.jsonl").read_text().splitlines():
        if not line:
            continue
        r = json.loads(line)
        ids = r["token_ids"]
        out["correct"].setdefault(r["id"], []).append(float(r["correct"]))
        out["looped"].setdefault(r["id"], []).append(float(detect(ids, think_end(ids, close_id)) is not None))
        out["tokens"].setdefault(r["id"], []).append(float(len(ids)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--base-forced")
    ap.add_argument("--arm-forced")
    ap.add_argument("--close-id", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    base, arm = load(args.base, args.close_id), load(args.arm, args.close_id)
    res = {"base": {k: float(stats.per_problem(v).mean()) for k, v in base.items()},
           "arm": {k: float(stats.per_problem(v).mean()) for k, v in arm.items()},
           "d_loop_share": stats.paired_difference(arm["looped"], base["looped"], seed=args.seed),
           "d_accuracy": stats.paired_difference(arm["correct"], base["correct"], seed=args.seed)}
    if args.base_forced and args.arm_forced:
        bf, af = load(args.base_forced, args.close_id), load(args.arm_forced, args.close_id)
        res["d_accuracy_forced"] = stats.paired_difference(af["correct"], bf["correct"], seed=args.seed)
        res["forcing_gain_base"] = stats.paired_difference(bf["correct"], base["correct"], seed=args.seed)
        res["token_ratio_forced"] = float(stats.per_problem(af["tokens"]).mean() / stats.per_problem(bf["tokens"]).mean())
    text = json.dumps(res, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
