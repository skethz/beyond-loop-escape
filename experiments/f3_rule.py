#!/usr/bin/env python3
"""F3 (the project log F-series): a base-only, pre-specified rule for choosing horizon heads. For every GDN head (layer L,
head h) of one base model, the head's memory is erased alone (A_log[L][h] += ln 4096, sp_p50's dose) and the change in
log p of the actual next token is measured, teacher-forced on the base's own loop samples, at
  onset   positions [t*, t* + 64)          (the first loop cycle: forming the loop)
  control positions [t* - 1024, t* - 512)  (ordinary reasoning before the loop)
Score s(L, h) = mean onset change - mean control change (negative: the head's memory supports loop formation more than
ordinary text). Partial forward from layer L (earlier layers cached from the base pass; capture only in the base pass).
Samples: base MATH-500 generations (0.8b: runs/m500/original; 2b: runs/s1/m500/q2b_base), looped (loopdetect),
  2048 <= t* <= 8192, the first 16 in file order.
Check: partial (no edit) vs full forward at the first GDN layer above 0, first sample (max abs diff of log p).
  f3_rule.py --family 0.8b|2b --out DIR [--limit N]
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from common import BASE, RUN_ROOT, require_output, write_json
from loopdetect import detect, think_end
from t40_sampler_law import load

FAM = {"0.8b": (BASE, RUN_ROOT / "runs/m500/original/generations.jsonl"),
       "2b": (RUN_ROOT / "models/qwen35_2b_text", RUN_ROOT / "runs/s1/m500/q2b_base/generations.jsonl")}
CLOSE, LO, HI, NS = 248069, 2048, 8192, 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAM))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via the shared GPU launcher")
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    ck, src = FAM[args.family]
    out = require_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    sel = []
    for l in src.read_text().split("\n"):
        if not l:
            continue
        r = json.loads(l)
        ids = r["token_ids"]
        t = detect(ids, think_end(ids, CLOSE))
        if t is not None and LO <= t <= HI and len(ids) >= t + 65:
            sel.append((r["id"], int(r["sample"]), list(r["prompt_ids"]), list(ids[:t + 65]), t))
        if len(sel) == NS:
            break
    assert len(sel) == NS, len(sel)
    if args.limit:
        sel = sel[:args.limit]
    run = {"status": "running", "family": args.family, "checkpoint": str(ck), "samples": [s[:2] for s in sel],
           "onsets": [s[4] for s in sel], "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "run.json", run)
    t0 = time.monotonic()
    M = load(Path(ck).resolve(strict=True), "cuda")
    dev = next(M.parameters()).device
    real = M.model.layers
    gdn = [i for i, l in enumerate(real) if hasattr(l, "linear_attn")]
    nh = real[gdn[0]].linear_attn.A_log.shape[0]
    run.update(gdn_layers=gdn, heads=nh, a_log_dtype=str(real[gdn[0]].linear_attn.A_log.dtype))

    class Stub(torch.nn.Module):
        def __init__(self, box, last):
            super().__init__()
            self.box, self.last = box, last

        def forward(self, hidden_states, *a, **k):
            return self.box["h"] if self.last else hidden_states

    cache, flag = {}, {"on": False}
    hooks = [real[L - 1].register_forward_hook((lambda L: lambda m, i, o: cache.__setitem__(L, o) if flag["on"] else None)(L))
             for L in gdn if L > 0]
    boxes = {L: {"h": None} for L in gdn}
    stubs = {L: torch.nn.ModuleList([Stub(boxes[L], i == L - 1) for i in range(L)] + list(real[L:])) for L in gdn if L > 0}
    d_on = np.zeros((len(sel), len(gdn), nh), np.float32)
    d_ctl = np.zeros_like(d_on)
    dlt = math.log(4096.0)
    for n, (_, _, p_ids, g_ids, t) in enumerate(sel):
        P = len(p_ids)
        x = torch.tensor([p_ids + g_ids], device=dev)
        pos = np.concatenate([np.arange(P + t - 1024, P + t - 512), np.arange(P + t, P + t + 64)])
        pi = torch.from_numpy(pos).to(dev)
        nxt = x[0, pi + 1]
        kind = np.concatenate([np.zeros(512, bool), np.ones(64, bool)])

        def lp_of(z):
            return torch.log_softmax(z.float(), -1).gather(1, nxt[:, None])[:, 0].cpu().numpy()

        M.model.layers = real
        flag["on"] = True
        base = lp_of(M(input_ids=x, use_cache=False, logits_to_keep=pi).logits[0])
        flag["on"] = False
        for j, L in enumerate(gdn):
            if L > 0:
                boxes[L]["h"] = cache[L]
                M.model.layers = stubs[L]
                if n == 0 and "check_partial_vs_full_max_abs" not in run:
                    run["check_partial_vs_full_max_abs"] = float(np.abs(lp_of(M(input_ids=x, use_cache=False,
                                                                                    logits_to_keep=pi).logits[0]) - base).max())
                    write_json(out / "run.json", run)
            A = real[L].linear_attn.A_log
            a0 = A.data.clone()
            for h in range(nh):
                A.data[h] = a0[h] + dlt
                d = lp_of(M(input_ids=x, use_cache=False, logits_to_keep=pi).logits[0]) - base
                A.data.copy_(a0)
                d_on[n, j, h], d_ctl[n, j, h] = d[kind].mean(), d[~kind].mean()
            M.model.layers = real
        cache.clear()
        print(n, t, round(time.monotonic() - t0, 1), flush=True)
    for h in hooks:
        h.remove()
    np.savez_compressed(out / "rule.npz", d_on=d_on, d_ctl=d_ctl, gdn=np.array(gdn))
    s = (d_on.mean(0) - d_ctl.mean(0)).ravel()
    order = np.argsort(s)
    ranks = {f"L{gdn[i // nh]}H{i % nh}": int(np.where(order == i)[0][0]) + 1 for i in range(len(s))}
    run.update(status="complete", top10=[f"L{gdn[i // nh]}H{i % nh}" for i in order[:10]],
               sp_ranks={k: ranks[k] for k in ("L12H12", "L13H4", "L14H7", "L14H9")}, n_heads=len(s),
               wall_seconds=time.monotonic() - t0, ended_utc=datetime.now(timezone.utc).isoformat())
    write_json(out / "run.json", run)


if __name__ == "__main__":
    main()
