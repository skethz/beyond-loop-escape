#!/usr/bin/env python3
"""S3f (the project log "S3f registration"): decoding-only forcing at an earlier point, for the efficiency frontier.

Starts from a complete plain run (--src) and its existing 32k cap-and-box run (--cb, cb2.py/cb3.py/cbg.py on that src).
Each row's plain token ids are cut at a variant-specific position, and the cut row is then forced exactly as in cb2.py:
FORCE is appended and up to ANSWER_TOKENS tokens are generated (round 0); if that answer is cut by its limit, has a
closed thinking span and no extractable prediction, BOX is appended and up to BOX_TOKENS are generated (round 1).
Variants (--variant):
  cap    cut at --cap N when the first N plain tokens hold no </think> and the row is longer than N.
  df     cut at the first loopdetect.detect position inside the thinking span (W 64, STEP 32, MIN_PRIOR 2, unchanged).
A row that is not cut gets, by definition, the same treatment as in the 32k run, so its result is copied from --cb
(marked "copied"); only cut rows are regenerated. Decoding of forced continuations follows the source run: frozen
SAMPLING for sampled sources (continuation seeds as in cb2.py: problem_seed + 7919 (round + 1) + 104729 sample), the
source's own greedy settings for greedy sources (as cbg.py). Grading as in cb2.py.
  s3f_cb.py --src RUNDIR --cb RUNDIR --variant {cap,df} [--cap N] --out DIR
  s3f_cb.py --selftest            (CPU, no model)
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from common import RUN_ROOT, MAIN, PRACTICE, SAMPLING, load_grader, problem_seed, require_output, \
    write_json
import loopdetect

FORCE = "\n</think>\n\n"
BOX = "\n\nThe final answer is $\\boxed{"
ANSWER_TOKENS = 4096
BOX_TOKENS = 64
SAMPLE_STRIDE = 104729


def cut_position(ids, close_id, variant, cap=None):
    """Return the cut position (exclusive) or None when the row keeps its 32k-run treatment."""
    if variant == "cap":
        if len(ids) > cap and close_id not in ids[:cap]:
            return cap
        return None
    if variant == "df":
        return loopdetect.detect(ids, loopdetect.think_end(ids, close_id))
    raise ValueError(variant)


def key(r):
    return (r["id"], r.get("sample", 0))


def decoding(src_run):
    s = src_run["sampling"]
    if s.get("temperature", None) == 0.0:
        g = {k: v for k, v in s.items() if k not in ("max_tokens", "seed")}
        return "greedy", g
    assert all(s.get(k) == v for k, v in SAMPLING.items()), s
    return "sampled", dict(SAMPLING)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path)
    ap.add_argument("--cb", type=Path)
    ap.add_argument("--variant", choices=("cap", "df"))
    ap.add_argument("--cap", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert (args.variant == "cap") == (args.cap is not None)
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via scripts/on_gpu.py")
    src_run = json.loads((args.src / "run.json").read_text())
    cb_run = json.loads((args.cb / "run.json").read_text())
    assert src_run["status"] == "complete" and not src_run.get("smoke")
    assert cb_run["status"] == "complete" and not cb_run.get("smoke") and Path(cb_run["src"]) == args.src, cb_run["src"]
    assert "repetition_penalty" not in src_run["sampling"]
    assert (cb_run["force"], cb_run["box"], cb_run["answer_tokens"], cb_run["box_tokens"]) == \
        (FORCE, BOX, ANSWER_TOKENS, BOX_TOKENS)
    mode, samp = decoding(src_run)
    ckpt = Path(src_run["checkpoint"])
    assert Path(cb_run["checkpoint"]) == ckpt
    out = require_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in (args.src / "generations.jsonl").read_text().split("\n") if l]
    cbr = {key(r): r for r in (json.loads(l) for l in (args.cb / "generations.jsonl").read_text().split("\n") if l)}
    assert sorted(cbr) == sorted(key(r) for r in rows) and len(cbr) == len(rows)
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
    grader = load_grader()
    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")
    force_ids = tok.encode(FORCE, add_special_tokens=False)
    box_ids = tok.encode(BOX, add_special_tokens=False)
    assert close_id in force_ids
    run = {"src": str(args.src), "cb": str(args.cb), "model": src_run["model"], "checkpoint": str(ckpt),
           "status": "running", "variant": args.variant, "cap": args.cap, "decoding": mode,
           "continuation_sampling": samp, "force": FORCE, "box": BOX, "answer_tokens": ANSWER_TOKENS,
           "box_tokens": BOX_TOKENS, "sample_stride": SAMPLE_STRIDE, "loopdetect": [loopdetect.W, loopdetect.STEP,
                                                                                    loopdetect.MIN_PRIOR],
           "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "run.json", run)
    t0 = time.monotonic()

    def grade_ids(ids, answer):
        text = tok.decode(ids, skip_special_tokens=True)
        pred, _ = grader.extract(text)
        return pred, bool(grader.is_correct(pred, answer)), text

    state = []
    for r in rows:
        c = cut_position(list(r["token_ids"]), close_id, args.variant, args.cap)
        state.append({"row": r, "cut": c, "ids": list(r["token_ids"][:c]) if c is not None else None,
                      "finish": None, "events": [] if c is None else [{"kind": "cut", "t": c}]})
    cut = [st for st in state if st["cut"] is not None]
    if cut:
        from vllm import LLM, SamplingParams
        llm = LLM(model=str(ckpt), dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=40960, seed=0)

        def run_batch(jobs, max_tokens, round_no):
            if not jobs:
                return
            prompts = [{"prompt_token_ids": st["row"]["prompt_ids"] + prefix} for st, prefix in jobs]
            params = [SamplingParams(n=1, max_tokens=max_tokens,
                                     seed=(problem_seed(problems[st["row"]["id"]]) + 7919 * (round_no + 1)
                                           + SAMPLE_STRIDE * st["row"].get("sample", 0)) & 0x7fffffff,
                                     **samp) for st, _ in jobs]
            for (st, prefix), o in zip(jobs, llm.generate(prompts, params)):
                s = o.outputs[0]
                st["ids"] = prefix + list(map(int, s.token_ids))
                st["finish"] = s.finish_reason

        jobs = []
        for st in cut:
            st["events"].append({"kind": "cap", "t": len(st["ids"])})
            jobs.append((st, st["ids"] + force_ids))
        run_batch(jobs, ANSWER_TOKENS, 0)
        jobs = []
        for st in cut:
            if st["finish"] == "length" and close_id in st["ids"] and not grade_ids(st["ids"], st["row"]["answer"])[0]:
                st["events"].append({"kind": "box", "t": len(st["ids"])})
                jobs.append((st, st["ids"] + box_ids))
        run_batch(jobs, BOX_TOKENS, 1)
    n, acc, tokens = len(state), 0, 0
    with (out / "generations.jsonl").open("w") as fh:
        for st in state:
            r = st["row"]
            b = cbr[key(r)]
            if st["cut"] is None:
                o = {"id": r["id"], "source": r.get("source"), "sample": r.get("sample", 0), "answer": r["answer"],
                     "plain_finish": r["finish_reason"], "cut": None, "copied": True, "events": b["events"],
                     "finish_reason": b["finish_reason"], "length": b["length"], "prediction": b["prediction"],
                     "correct": bool(b["correct"]), "plain_correct": bool(b["stage_correct"][0]),
                     "text_tail": b["text_tail"]}
            else:
                pred, hit, text = grade_ids(st["ids"], r["answer"])
                o = {"id": r["id"], "source": r.get("source"), "sample": r.get("sample", 0), "answer": r["answer"],
                     "plain_finish": r["finish_reason"], "cut": st["cut"], "copied": False, "events": st["events"],
                     "finish_reason": st["finish"], "length": len(st["ids"]), "prediction": pred, "correct": hit,
                     "plain_correct": bool(b["stage_correct"][0]), "text_tail": text[-3000:]}
            acc += o["correct"]
            tokens += o["length"]
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    run.update(status="complete", ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - t0,
               scores={"acc": acc / n, "n": n, "cut": len(cut), "mean_tokens": tokens / n,
                       "boxed": sum(any(e["kind"] == "box" for e in st["events"]) for st in cut)})
    write_json(out / "run.json", run)
    print(json.dumps(run["scores"]), flush=True)


def selftest():
    C = 7
    distinct = list(range(1000, 1300))
    cyc = list(range(5000, 5020))
    loop = distinct + cyc * 30                                  # unclosed, loops after 300
    closed = distinct + [C] + list(range(2000, 2100))           # closes at 300
    late = distinct + cyc * 30 + [C] + [1, 2]                   # loop inside thinking, closes later
    assert cut_position(loop, C, "cap", 256) == 256
    assert cut_position(loop, C, "cap", 900) is None            # len 900 is not > 900
    assert cut_position(closed, C, "cap", 256) == 256           # close at index 300 is not in the first 256
    assert cut_position(closed, C, "cap", 301) is None          # close at index 300 is within the first 301
    t = cut_position(loop, C, "df")
    assert t is not None and 300 < t <= 300 + 64 + 60 + 32, t
    assert cut_position(late, C, "df") == t
    assert cut_position(closed, C, "df") is None
    assert cut_position(cyc * 30 + [C], C, "df") == loopdetect.detect(cyc * 30)
    assert decoding({"sampling": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 9, "seed": 1}})[0] == "greedy"
    assert decoding({"sampling": dict(SAMPLING, max_tokens=32768)})[0] == "sampled"
    print("selftest ok", t)


if __name__ == "__main__":
    main()
