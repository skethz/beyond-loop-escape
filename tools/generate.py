#!/usr/bin/env python3
"""Plain generation under the frozen protocol (or its greedy variant), keeping token ids. GPU, vLLM.

  generate.py --model CKPT_DIR --data math500.jsonl --grader PATH/mathqa.py --out RUN_DIR [--greedy] [--limit N]
--data: JSON lines with fields id, problem, answer (the data files of the released evaluator).
Writes RUN_DIR/generations.jsonl (one row per sample) and RUN_DIR/run.json.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loopedits import decoding  # noqa: E402
from loopedits.grading import load_grader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--grader", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--greedy", action="store_true", help="temperature 0, no presence penalty, one sample")
    ap.add_argument("--limit", type=int, default=0, help="smoke test on the first N problems")
    ap.add_argument("--max-tokens", type=int, default=decoding.MAX_TOKENS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in args.data.read_text().splitlines() if l]
    if args.limit:
        rows = rows[:args.limit]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    grader = load_grader(args.grader)
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    prompts = [tok.apply_chat_template([{"role": "user", "content": grader.build_prompt(r["problem"])}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    sampling = dict(decoding.GREEDY if args.greedy else decoding.FROZEN, max_tokens=args.max_tokens, seed=0)
    n = 1 if args.greedy else decoding.SAMPLES
    run = {"model": str(args.model), "data": args.data.name, "n_problems": len(rows), "samples": n,
           "sampling": sampling, "smoke": bool(args.limit) or args.max_tokens != decoding.MAX_TOKENS,
           "status": "generating"}
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    t0 = time.monotonic()
    llm = LLM(model=str(args.model), dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=args.max_tokens + 2048, seed=0)
    outputs = llm.generate(prompts, SamplingParams(n=n, **sampling))
    assert len(outputs) == len(rows)
    total = correct = cut = tokens = 0
    with (args.out / "generations.jsonl").open("w") as fh:
        for r, o in zip(rows, outputs):
            assert len(o.outputs) == n
            for s in o.outputs:
                assert s.finish_reason in ("stop", "length"), s.finish_reason
                pred, _ = grader.extract(s.text)
                hit = bool(grader.is_correct(pred, r["answer"]))
                total += 1
                correct += hit
                cut += s.finish_reason == "length"
                tokens += len(s.token_ids)
                fh.write(json.dumps({"id": r["id"], "sample": s.index, "problem": r["problem"], "answer": r["answer"],
                                     "text": s.text, "prediction": pred, "correct": hit, "length": len(s.token_ids),
                                     "finish_reason": s.finish_reason, "prompt_ids": list(o.prompt_token_ids),
                                     "token_ids": list(map(int, s.token_ids))}, ensure_ascii=False) + "\n")
    run.update(status="complete", wall_seconds=time.monotonic() - t0,
               scores={"accuracy": correct / total, "capped_share": cut / total, "mean_tokens": tokens / total,
                       "n": total})
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run["scores"]))


if __name__ == "__main__":
    main()
