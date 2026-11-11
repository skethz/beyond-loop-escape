#!/usr/bin/env python3
"""S1y (the project log): cb2.py with the problem lookup extended to the other frozen-evaluator sets (olympiad, amc23, minerva);
identical otherwise. T0b wrapper (cap-force + box-force) for multi-sample sources such as math500.py outputs (the project log T4).

Same stages, texts and limits as cb.py, which stays frozen for the panel T0b runs. Differences:
  - problems are looked up in practice data and MATH-500;
  - continuation seeds add 104729 * sample, so the n = 4 samples of a problem get distinct streams
    (for sample 0 the seeds equal cb.py's).
  cb2.py --src RUNDIR --out DIR [--allow-smoke]
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from common import RUN_ROOT, MAIN, PRACTICE, SAMPLING, load_grader, problem_seed, require_output, \
    write_json

FORCE = "\n</think>\n\n"
BOX = "\n\nThe final answer is $\\boxed{"
ANSWER_TOKENS = 4096
BOX_TOKENS = 64
SAMPLE_STRIDE = 104729


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-smoke", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via scripts/on_gpu.py")
    src_run = json.loads((args.src / "run.json").read_text())
    assert src_run["status"] == "complete" and (args.allow_smoke or not src_run.get("smoke"))
    assert "repetition_penalty" not in src_run["sampling"], "CB applies to plain runs only"
    ckpt = Path(src_run["checkpoint"])
    out = require_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in (args.src / "generations.jsonl").read_text().split("\n") if l]
    problems = {}
    for f in (PRACTICE / "math_train.jsonl", PRACTICE / "gsm8k_train.jsonl", MAIN / "evaluator/data/math500.jsonl",
              *(MAIN / f"evaluator/data/{d}.jsonl" for d in ("olympiad", "amc23", "minerva"))):
        for l in f.read_text().split("\n"):
            if l:
                r = json.loads(l)
                assert problems.get(r["id"], r["problem"]) == r["problem"]
                problems[r["id"]] = r["problem"]
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("VLLM_CACHE_ROOT", str(RUN_ROOT / "cache/vllm"))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    grader = load_grader()
    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")
    force_ids = tok.encode(FORCE, add_special_tokens=False)
    box_ids = tok.encode(BOX, add_special_tokens=False)
    assert close_id in force_ids
    run = {"src": str(args.src), "model": src_run["model"], "checkpoint": str(ckpt), "status": "running",
           "smoke": bool(src_run.get("smoke")), "force": FORCE, "box": BOX, "answer_tokens": ANSWER_TOKENS,
           "box_tokens": BOX_TOKENS, "sample_stride": SAMPLE_STRIDE,
           "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "run.json", run)
    t0 = time.monotonic()
    llm = LLM(model=str(ckpt), dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=40960, seed=0)

    def grade(st):
        text = tok.decode(st["ids"], skip_special_tokens=True) if st["events"] else st["row"]["text"]
        pred, _ = grader.extract(text)
        return pred, bool(grader.is_correct(pred, st["row"]["answer"])), text

    def run_batch(jobs, max_tokens, round_no):
        if not jobs:
            return
        prompts = [{"prompt_token_ids": st["row"]["prompt_ids"] + prefix} for st, prefix in jobs]
        params = [SamplingParams(n=1, max_tokens=max_tokens,
                                 seed=(problem_seed(problems[st["row"]["id"]]) + 7919 * (round_no + 1)
                                       + SAMPLE_STRIDE * st["row"].get("sample", 0)) & 0x7fffffff,
                                 **SAMPLING) for st, _ in jobs]
        for (st, prefix), o in zip(jobs, llm.generate(prompts, params)):
            s = o.outputs[0]
            st["ids"] = prefix + list(map(int, s.token_ids))
            st["finish"] = s.finish_reason

    state = [{"row": r, "ids": list(r["token_ids"]), "finish": r["finish_reason"], "events": [], "stage": []}
             for r in rows]
    for st in state:
        st["stage"].append(grade(st)[1])
    jobs = []
    for st in state:
        if st["finish"] == "length" and close_id not in st["ids"]:
            st["events"].append({"kind": "cap", "t": len(st["ids"])})
            jobs.append((st, st["ids"] + force_ids))
    run_batch(jobs, ANSWER_TOKENS, 0)
    for st in state:
        st["stage"].append(grade(st)[1])
    jobs = []
    for st in state:
        if st["finish"] == "length" and close_id in st["ids"] and not grade(st)[0]:
            st["events"].append({"kind": "box", "t": len(st["ids"])})
            jobs.append((st, st["ids"] + box_ids))
    run_batch(jobs, BOX_TOKENS, 1)
    n = len(state)
    acc = [0, 0, 0]
    with (out / "generations.jsonl").open("w") as fh:
        for st in state:
            pred, hit, text = grade(st)
            st["stage"].append(hit)
            for k in range(3):
                acc[k] += st["stage"][k]
            r = st["row"]
            fh.write(json.dumps({"id": r["id"], "source": r.get("source"), "sample": r.get("sample", 0),
                                 "answer": r["answer"], "plain_finish": r["finish_reason"], "events": st["events"],
                                 "finish_reason": st["finish"], "length": len(st["ids"]), "prediction": pred,
                                 "correct": hit, "stage_correct": st["stage"], "text_tail": text[-3000:]},
                                ensure_ascii=False) + "\n")
    run.update(status="complete", ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - t0,
               scores={"plain": acc[0] / n, "cap_force": acc[1] / n, "cap_box": acc[2] / n, "n": n,
                       "capped": sum(any(e["kind"] == "cap" for e in st["events"]) for st in state),
                       "boxed": sum(any(e["kind"] == "box" for e in st["events"]) for st in state)})
    write_json(out / "run.json", run)
    print(json.dumps(run["scores"]), flush=True)


if __name__ == "__main__":
    main()
