#!/usr/bin/env python3
"""T40: the exact generation sampler on the fixed T3 windows (the project log T40). GPU via run_gpu.sh; --cpu-test on CPU.

For each T3 prefix (64 base loop windows [t*, t* + 512) and 43 control windows), teacher-forces the base text through
one model and, at every window position, rebuilds the panel sampler law exactly as vLLM applies it in gen.py:
  logits - 1.5 * [token already in the generated text before this position]   (presence penalty, output tokens only)
  / 0.6 (temperature), top-k 20, then top-p 0.95 on the top-k-renormalized probabilities (vLLM's ascending-cumsum
  rule: drop tokens whose ascending cumulative mass is <= 0.05, always keep the largest), renormalize -> q_t.
Per position: dev_t = 1 - q_t(base next token); open_t = [nucleus has >= 2 tokens]; end_t = q_t(TERM) with
TERM = {</think>, EOS ids}; wait_t = q_t(first token of 'Wait' / ' Wait'); excl_t = [q_t(base next token) = 0].
Per window: D = sum dev, O = sum open, E = sum end, W = sum wait, X = sum excl, and the raw-softmax NLL.
Per-position dev (float16) and open (bool) are saved for cross-model comparison.
  t40_sampler_law.py --model NAME --out DIR [--cpu-test]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from common import BASE, RUN_ROOT, EDITS, MAIN, SAMPLING, checkpoint_path, require_output, write_json

T3 = RUN_ROOT / "runs/t3"
EOS = 248044


def load(ckpt, device):
    sys.path.insert(0, str(MAIN / "scripts"))
    import torch
    if device == "cuda":
        import qwen_sourceprecision_forward_worker as W  # frozen loader: bf16, eager attention, key mapping
        return W._load_hf(ckpt)
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="eager", key_mapping={r"^model\.language_model\.": "model."}, output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), info
    return model.eval()


def sampler_law(z, pen_mask, temp, top_k, top_p, pp):
    """z: [n, V] float32 raw logits; pen_mask: [n, V] bool. Returns q: [n, V] float32 (vLLM order)."""
    import torch
    z = z - pp * pen_mask.float()
    z = z / temp
    kth = torch.topk(z, top_k, dim=-1).values[:, -1:]
    z = z.masked_fill(z < kth, float("-inf"))
    zs, idx = torch.sort(z, dim=-1, descending=False)
    ps = zs.softmax(-1)
    cs = ps.cumsum(-1)
    drop = cs <= 1 - top_p
    drop[:, -1] = False
    zs = zs.masked_fill(drop, float("-inf"))
    z = torch.empty_like(z).scatter_(-1, idx, zs)
    return z.softmax(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpu-test", action="store_true")
    args = ap.parse_args()
    device = "cpu" if args.cpu_test else "cuda"
    if device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via scripts/on_gpu.py")
    spec = json.loads((T3 / "prefixes.json").read_text())
    assert spec["status"] == "complete"
    prefixes = spec["prefixes"]
    if args.cpu_test:
        prefixes = [dict(p) for p in (prefixes[0], next(q for q in prefixes if q["set"] == "ctrl"))]
        for p in prefixes:
            p["ids"], p["win_start"], p["win_len"] = p["ids"][:400], 336, 64
    out = require_output(args.out)
    out.mkdir(parents=True, exist_ok=False)

    import torch
    from transformers import AutoTokenizer
    if device == "cpu":
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.model.startswith("/"):
        ckpt = Path(args.model)
    elif args.model == "original" or args.model in EDITS:
        ckpt = checkpoint_path(args.model)
    else:
        ckpt = RUN_ROOT / "ckpt" / args.model
    ckpt = ckpt.resolve(strict=True)
    model = load(ckpt, device)
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    close_id = spec["close_id"]
    assert tok.convert_tokens_to_ids("</think>") == close_id
    term = sorted({close_id, EOS, tok.eos_token_id})
    wait_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("Wait", " Wait")})
    S = SAMPLING
    assert S == {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

    per, dev_all, open_all, t0 = [], {}, {}, time.time()
    for p in prefixes:
        ids = torch.tensor(p["ids"], device=device)
        r0, r1, pl = p["win_start"], p["win_start"] + p["win_len"], p["prompt_len"]
        assert pl <= r0 - 1 and 1 <= r0 < r1 <= len(p["ids"])
        with torch.inference_mode():
            hs = model.model(input_ids=ids[None], use_cache=False).last_hidden_state
            z = model.lm_head(hs[0, r0 - 1:r1 - 1]).float()
        n, V = z.shape
        tgt = ids[r0:r1]
        # presence mask: row t predicts ids[r0 + t]; generated text before it is ids[pl : r0 + t]
        pen = torch.zeros(n, V, dtype=torch.bool, device=device)
        pen[:, ids[pl:r0]] = True
        win = ids[r0:r1 - 1].tolist()
        first = {}
        for k, v in enumerate(win):
            first.setdefault(v, k)
        for v, k in first.items():
            pen[k + 1:, v] = True
        q = sampler_law(z, pen, S["temperature"], S["top_k"], S["top_p"], S["presence_penalty"])
        qa = q.gather(1, tgt[:, None])[:, 0]
        dev = 1 - qa
        opn = (q > 0).sum(-1) >= 2
        end = q[:, term].sum(-1)
        wait = q[:, wait_ids].sum(-1)
        logp = torch.log_softmax(z, -1)
        rec = {"id": p["id"], "set": p["set"], "t_star": p.get("t_star"), "n": n,
               "D": float(dev.sum()), "O": int(opn.sum()), "E": float(end.sum()), "W": float(wait.sum()),
               "X": int((qa == 0).sum()), "E_max": float(end.max()),
               "nll_raw": float(-logp.gather(1, tgt[:, None]).mean()),
               "pclose_raw_mean": float(logp[:, close_id].exp().mean())}
        per.append(rec)
        dev_all[p["id"]] = dev.cpu().numpy().astype(np.float16)
        open_all[p["id"]] = opn.cpu().numpy()
        del z, q, pen, logp, hs
    np.savez_compressed(out / "positions.npz", **{f"dev__{k}": v for k, v in dev_all.items()},
                        **{f"open__{k}": v for k, v in open_all.items()})
    summary = {}
    for s in ("loop", "ctrl"):
        items = [r for r in per if r["set"] == s]
        if items:
            summary[s] = {"n": len(items), **{k: float(np.mean([r[k] for r in items]))
                                               for k in ("D", "O", "E", "W", "X", "E_max", "nll_raw", "pclose_raw_mean")}}
    write_json(out / "run.json", {"status": "complete", "model": args.model, "checkpoint": str(ckpt),
                                  "cpu_test": args.cpu_test, "term_ids": term, "wait_ids": wait_ids,
                                  "sampling": S, "seconds": time.time() - t0, "summary": summary, "per_prefix": per})
    print("t40 complete", args.model, {s: v["n"] for s, v in summary.items()}, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
