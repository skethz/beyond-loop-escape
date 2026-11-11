#!/usr/bin/env python3
"""FP3 (the project log FP3 registration): continuation after c complete cycles (c in 1, 2, 3, 5, 8). GPU, vLLM. Derived from
fp2_cont.py; differences: classes short (p < 64) and mid (64 <= p < 256; every qualifying sample, at least 12, since few stay periodic for 8 cycles); the base loop must stay periodic for at least
8 cycles from its start a (ids[i] == ids[i - p] for a + p <= i < a + 8p); prefixes prompt + ids[:a + c p].
fp2_cont.py docstring follows. FP2 (the project log FP2 registration): conditional continuation from base loop states.
Samples (2B base MATH-500 runs/s1/m500/q2b_base, file order, at most one sample per problem): looped (loopdetect) with
t* <= 16384; period p at t* (fp_analyze.period); class short: p < 64, long: p >= 1024; the first 32 of each class.
Loop start a: r = the largest run with ids[t* - j] == ids[t* - j - p] for j = 1..r, and a = t* - r - p (cycle 1 is
ids[a:a + p], cycle 2 starts at a + p).
Prefixes: F (entry) = prompt_ids + ids[:a + p] (one complete cycle); M (maintenance) = prompt_ids + ids[:t*].
Each prefix is continued 4 times for 128 tokens with temperature 0.6, top_p 0.95, top_k 20, presence_penalty 0 and
request seed 1000 + request index (common random numbers across models).
  fp2_cont.py --model /ABS --out DIR [--limit N]
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from common import RUN_ROOT, require_output, write_json
from fp_analyze import period
from loopdetect import detect, think_end

SRC = RUN_ROOT / "runs/s1/m500/q2b_base/generations.jsonl"
CLOSE, TMAX, NCLS, NREP, NTOK = 248069, 16384, 32, 4, 128
CS = (1, 2, 3, 5, 8)


def select():
    out, seen, cnt = [], set(), {"short": 0, "mid": 0}
    for l in SRC.read_text().split("\n"):
        if not l:
            continue
        r = json.loads(l)
        if r["id"] in seen:
            continue
        ids = r["token_ids"]
        t = detect(ids, think_end(ids, CLOSE))
        if t is None or t > TMAX:
            continue
        p = period(ids, t)
        cls = "short" if p < 64 else "mid" if p < 256 else None
        if cls is None or cnt[cls] == NCLS:
            continue
        j = 1
        while t - j - p >= 0 and ids[t - j] == ids[t - j - p]:
            j += 1
        a = t - (j - 1) - p
        assert a >= 0 and t - a >= p + 64, (t, a, p)
        if a + 8 * p > len(ids) or any(ids[i] != ids[i - p] for i in range(a + p, a + 8 * p)):
            continue
        seen.add(r["id"])
        cnt[cls] += 1
        out.append({"id": r["id"], "sample": int(r["sample"]), "cls": cls, "p": int(p), "t": int(t), "a": int(a),
                    "prompt_ids": list(r["prompt_ids"]), "ids": ids[:a + 8 * p]})
        if cnt["short"] == NCLS and cnt["mid"] == NCLS:
            break
    assert cnt["short"] == NCLS and cnt["mid"] >= 12, cnt  # FP3: mid = every qualifying sample (>= 12)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via the shared GPU launcher")
    out = require_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    sel = select()
    if args.limit:
        sel = sel[:args.limit]
    run = {"status": "running", "model": args.model, "n": len(sel), "limit": args.limit,
           "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "run.json", run)
    t0 = time.monotonic()
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("VLLM_CACHE_ROOT", str(RUN_ROOT / "cache/vllm"))
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=34816, seed=0)
    reqs, meta = [], []
    for i, s in enumerate(sel):
        for pos, end in ((c, s["a"] + c * s["p"]) for c in CS):
            reqs.append(TokensPrompt(prompt_token_ids=s["prompt_ids"] + s["ids"][:end]))
            meta.append({"i": i, "id": s["id"], "sample": s["sample"], "cls": s["cls"], "p": s["p"], "t": s["t"],
                         "a": s["a"], "pos": pos, "end": end})
    params = [SamplingParams(n=NREP, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0, max_tokens=NTOK,
                             seed=1000 + k) for k in range(len(reqs))]
    outs = llm.generate(reqs, params)
    with (out / "continuations.jsonl").open("w") as fh:
        for m, o in zip(meta, outs):
            assert len(o.outputs) == NREP
            fh.write(json.dumps({**m, "outs": [list(map(int, c.token_ids)) for c in o.outputs]}) + "\n")
    run.update(status="complete", n_requests=len(reqs), wall_seconds=time.monotonic() - t0,
               ended_utc=datetime.now(timezone.utc).isoformat())
    write_json(out / "run.json", run)


if __name__ == "__main__":
    main()
