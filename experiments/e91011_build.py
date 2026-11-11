#!/usr/bin/env python3
"""E9 + E10 checkpoints (the project log "E9 + E10 + E11 registration"). CPU. E11 uses existing checkpoints only.
E9  (4B; subsets of the base-only rule's heads, runs/x/f3/4b top10[:4] = the heads of ckpt q4b_alog_rule4):
      q4b_alog_s_<head>   one rule head each (4 checkpoints)
      q4b_alog_early2     the two rule heads in the lowest layers
      q4b_alog_late2      the two rule heads in the highest layers
E10 (0.8B and 2B; the rule's heads split by zero-input horizon tau0 = 1/(exp(A_log) softplus(dt_bias)) computed here
     from the stored base values):
      q{08,2b}_alog_rule_long2    the two rule heads with the longest tau0
      q{08,2b}_alog_rule_short2   the two rule heads with the shortest tau0
     Rule heads: runs/f3/0.8b and runs/f3/2b top10[:4] (= ckpt q08_alog_rule4 and q2b_alog_rule4).
Every subset is asserted to lie inside the matching rule4 checkpoint's heads (ckpt/edits_manifest.json). The edit is
x_build.alog: A_log += ln 4096 at the listed heads; only those entries change (asserted there); non-weight files copied;
manifest entries added. --dry prints the head sets and tau0 and writes nothing. --out DIR writes DIR/run.json.
  e91011_build.py [--out DIR] [--dry]
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from safetensors.torch import load_file

import x_build
from common import BASE, RUN_ROOT, require_output, write_json

KB = "model.language_model.layers.{}.linear_attn.dt_bias"
RULE = {"0.8b": ("runs/f3/0.8b", "q08_alog_rule4", "q08"), "2b": ("runs/f3/2b", "q2b_alog_rule4", "q2b"),
        "4b": ("runs/x/f3/4b", "q4b_alog_rule4", "q4b")}
fmt = lambda v: [f"L{L}H{h}" for L, h in v]


def tau0(base, L, h):
    a = float(base[x_build.KA.format(L)][h])
    b = float(base[KB.format(L)][h].float())
    return 1.0 / (math.exp(a) * math.log1p(math.exp(b)))


def plan(fam, base, manifest):
    run, ck, pre = RULE[fam]
    heads = x_build.heads_of(run)
    assert sorted(fmt(heads)) == sorted(manifest[ck]["heads"]), (fam, heads, manifest[ck]["heads"])
    t = {f"L{L}H{h}": tau0(base, L, h) for L, h in heads}
    if fam == "4b":
        by_layer = sorted(heads, key=lambda x: (x[0], x[1]))
        sets = {f"{pre}_alog_s_L{L}H{h}": [(L, h)] for L, h in heads}
        sets[f"{pre}_alog_early2"] = by_layer[:2]
        sets[f"{pre}_alog_late2"] = by_layer[2:]
    else:
        by_tau = sorted(heads, key=lambda x: -t[f"L{x[0]}H{x[1]}"])
        sets = {f"{pre}_alog_rule_long2": by_tau[:2], f"{pre}_alog_rule_short2": by_tau[2:]}
    for v in sets.values():
        assert set(v) <= set(heads) and len(set(v)) == len(v)
    return heads, t, sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry", action="store_true", help="print the head sets and tau0; writes nothing")
    args = ap.parse_args()
    x_build.M["0.8b"] = Path(BASE)
    mpath = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(mpath.read_text())
    rec = {}
    for fam in ("0.8b", "2b", "4b"):
        base = load_file(str(x_build.M[fam] / "model.safetensors"))
        heads, t, sets = plan(fam, base, manifest)
        rec[fam] = {"rule_heads": fmt(heads), "tau0": t, "sets": {k: fmt(v) for k, v in sets.items()}}
        print(json.dumps({fam: rec[fam]}), flush=True)
        if not args.dry:
            for name, v in sets.items():
                x_build.alog(fam, name, v, manifest, mpath, base)
        del base
    if args.out and not args.dry:
        out = require_output(args.out)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run.json", {**rec, "status": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
