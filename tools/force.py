#!/usr/bin/env python3
"""Forced termination of a finished plain run. GPU, vLLM.

  force.py --src RUN_DIR --grader PATH/mathqa.py --out OUT_DIR                 (at the run's own token limit)
  force.py --src RUN_DIR --grader PATH/mathqa.py --out OUT_DIR --cap 16384     (the base forced at an earlier limit)
  force.py --src RUN_DIR --grader PATH/mathqa.py --out OUT_DIR --at-loop       (forced at the first detected loop)
Continuations use the source run's sampling settings (greedy stays greedy) with per-round, per-sample seeds.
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
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--grader", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int)
    ap.add_argument("--at-loop", action="store_true")
    args = ap.parse_args()
    assert not (args.cap and args.at_loop)
    src = json.loads((args.src / "run.json").read_text())
    assert src["status"] == "complete"
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in (args.src / "generations.jsonl").read_text().splitlines() if l]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    grader = load_grader(args.grader)
    tok = AutoTokenizer.from_pretrained(src["model"], local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")
    force_ids = tok.encode(decoding.FORCE, add_special_tokens=False)
    box_ids = tok.encode(decoding.BOX, add_special_tokens=False)
    assert close_id in force_ids
    sampling = {k: v for k, v in src["sampling"].items() if k not in ("max_tokens", "seed")}
    t0 = time.monotonic()
    llm = LLM(model=src["model"], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=40960, seed=0)

    def grade(st):
        text = tok.decode(st["ids"], skip_special_tokens=True) if st["events"] else st["row"]["text"]
        pred, _ = grader.extract(text)
        return pred, bool(grader.is_correct(pred, st["row"]["answer"]))

    def run_batch(jobs, max_tokens, round_no):
        if not jobs:
            return
        prompts = [{"prompt_token_ids": st["row"]["prompt_ids"] + prefix} for st, prefix in jobs]
        params = [SamplingParams(n=1, max_tokens=max_tokens, seed=decoding.continuation_seed(
            st["row"]["problem"], round_no, st["row"].get("sample", 0)), **sampling) for st, _ in jobs]
        for (st, prefix), o in zip(jobs, llm.generate(prompts, params)):
            s = o.outputs[0]
            st["ids"] = prefix + list(map(int, s.token_ids))
            st["finish"] = s.finish_reason

    state = [{"row": r, "ids": list(r["token_ids"]), "finish": r["finish_reason"], "events": []} for r in rows]
    jobs = []
    for st in state:
        if args.cap or args.at_loop:
            c = decoding.cut_position(st["ids"], close_id, "cap" if args.cap else "loop", args.cap)
            if c is not None:
                st["ids"], st["finish"] = st["ids"][:c], "length"
                st["events"].append({"kind": "cut", "t": c})
        if decoding.needs_force(st["ids"], st["finish"], close_id):
            st["events"].append({"kind": "force", "t": len(st["ids"])})
            jobs.append((st, st["ids"] + force_ids))
    run_batch(jobs, decoding.ANSWER_TOKENS, 0)
    jobs = []
    for st in state:
        if decoding.needs_box(st["ids"], st["finish"], close_id, grade(st)[0]):
            st["events"].append({"kind": "box", "t": len(st["ids"])})
            jobs.append((st, st["ids"] + box_ids))
    run_batch(jobs, decoding.BOX_TOKENS, 1)
    correct = tokens = 0
    with (args.out / "generations.jsonl").open("w") as fh:
        for st in state:
            pred, hit = grade(st)
            correct += hit
            tokens += len(st["ids"])
            r = st["row"]
            fh.write(json.dumps({"id": r["id"], "sample": r.get("sample", 0), "answer": r["answer"],
                                 "plain_finish": r["finish_reason"], "events": st["events"],
                                 "finish_reason": st["finish"], "length": len(st["ids"]), "prediction": pred,
                                 "correct": hit, "token_ids": st["ids"]}, ensure_ascii=False) + "\n")
    n = len(state)
    run = {"src": str(args.src), "model": src["model"], "cap": args.cap, "at_loop": args.at_loop, "status": "complete",
           "sampling": sampling, "wall_seconds": time.monotonic() - t0,
           "scores": {"accuracy": correct / n, "mean_tokens": tokens / n, "n": n,
                      "forced": sum(any(e["kind"] == "force" for e in st["events"]) for st in state),
                      "boxed": sum(any(e["kind"] == "box" for e in st["events"]) for st in state)}}
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run["scores"]))


if __name__ == "__main__":
    main()
