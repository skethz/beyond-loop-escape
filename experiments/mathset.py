#!/usr/bin/env python3
"""S1y (the project log): math500.py for another frozen-evaluator data set (--data math500|olympiad|amc23|minerva); identical
otherwise. MATH-500 plain generation with the frozen evaluator's protocol (scripts/qwen_math_evaluate.py), keeping ids.

Same data file, prompts, sampling dict (n = 4, seed 0) and LLM settings as the frozen evaluator; any
checkpoint. Writes the frozen fields plus prompt_ids and token_ids, so cb2.py can apply the T0b wrapper.
Check (the project log T4): on the original checkpoint every sample must match artifacts/qwen_math500_r0/original.
  math500.py --model original|<edit name>|/abs/ckpt --out DIR [--limit N --max-tokens M]  (limit = smoke)
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

from common import RUN_ROOT, MAIN, checkpoint_path, load_grader, require_output, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--data", default="math500", choices=["math500", "olympiad", "amc23", "minerva"])
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via scripts/on_gpu.py")
    out = require_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(MAIN / "scripts"))
    import qwen_math_evaluate as F  # frozen evaluator, read-only
    sampling = dict(F.SAMPLING)
    smoke = bool(args.limit or args.max_tokens)
    if args.max_tokens:
        sampling["max_tokens"] = args.max_tokens
    ckpt = Path(args.model) if args.model.startswith("/") else checkpoint_path(args.model)
    rows = [json.loads(l) for l in (MAIN / f"evaluator/data/{args.data}.jsonl").read_text().splitlines() if l]
    if args.limit:
        rows = rows[:args.limit]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("VLLM_CACHE_ROOT", str(RUN_ROOT / "cache/vllm"))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    grader = load_grader()
    assert not grader.is_correct(None, "2")
    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    prompts = [tok.apply_chat_template([{"role": "user", "content": grader.build_prompt(r["problem"])}],
               tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    run = {"model": args.model, "checkpoint": str(ckpt), "set": args.data, "n_problems": len(rows), "samples": 4,
           "smoke": smoke, "sampling": sampling, "protocol": "frozen qwen_math_evaluate.py settings, ids kept",
           "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "started_utc": datetime.now(timezone.utc).isoformat(),
           "status": "generating"}
    write_json(out / "run.json", run)
    t0 = time.monotonic()
    llm = LLM(model=str(ckpt), dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=34816, seed=0)
    outputs = llm.generate(prompts, SamplingParams(n=4, **sampling))
    assert len(outputs) == len(rows)
    total = correct = cut = 0
    per = []
    with (out / "generations.jsonl").open("w") as fh:
        for r, o in zip(rows, outputs):
            assert len(o.outputs) == 4
            hits = []
            for s in o.outputs:
                assert s.finish_reason in ("stop", "length"), s.finish_reason
                pred, _ = grader.extract(s.text)
                hit = bool(grader.is_correct(pred, r["answer"]))
                hits.append(int(hit))
                total += 1
                correct += hit
                cut += s.finish_reason == "length"
                fh.write(json.dumps({"id": r["id"], "source": args.data, "sample": s.index, "answer": r["answer"],
                                     "text": s.text, "prediction": pred, "correct": hit, "length": len(s.token_ids),
                                     "finish_reason": s.finish_reason, "prompt_ids": list(o.prompt_token_ids),
                                     "token_ids": list(map(int, s.token_ids))}, ensure_ascii=False) + "\n")
            per.append({"id": r["id"], "correct": hits})
    write_json(out / "per_problem.json", per)
    run.update(status="complete", ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - t0,
               scores={"accuracy": correct / total, "cut_share": cut / total, "correct": correct, "total": total,
                       "cut": cut})
    write_json(out / "run.json", run)
    print(json.dumps(run["scores"]), flush=True)


if __name__ == "__main__":
    main()
