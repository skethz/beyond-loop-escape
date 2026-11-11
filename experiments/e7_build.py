#!/usr/bin/env python3
"""E7 checkpoints (the project log "E4c + E6 + E7 registration"). CPU.
  q08_alog_rule4     A_log += ln 4096 at the F3 0.8B top-4 heads (runs/f3/0.8b/run.json top10[:4]; F3 is the same
                     base-only rule as for 2B; it read only base generations runs/m500/original)
  q08_alog_rulectl4  the same at their A_log-matched same-layer controls (x_build.matched_controls, unchanged)
Source: the original Qwen3.5-0.8B (common.BASE). Built with x_build's alog/save (only the intended A_log entries change,
asserted; non-weight files copied; manifest entries in ckpt/edits_manifest.json). --out DIR writes DIR/run.json.
  e7_build.py [--out DIR] [--dry]
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from safetensors.torch import load_file

import x_build
from common import BASE, RUN_ROOT, require_output, write_json

SP = [(12, 12), (13, 4), (14, 7), (14, 9)]  # sp_p50's heads, for the overlap report only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dry", action="store_true", help="print the head sets and exit; writes nothing")
    args = ap.parse_args()
    x_build.M["0.8b"] = Path(BASE)
    base = load_file(str(Path(BASE) / "model.safetensors"))
    rule = x_build.heads_of("runs/f3/0.8b")
    ctl = x_build.matched_controls(base, rule)
    fmt = lambda v: [f"L{L}H{h}" for L, h in v]
    rec = {"q08_rule": fmt(rule), "q08_ctl": fmt(ctl), "rule_overlap_sp": fmt(sorted(set(rule) & set(SP))),
           "ctl_overlap_sp": fmt(sorted(set(ctl) & set(SP))),
           "a_log": {f"L{L}H{h}": float(base[x_build.KA.format(L)][h]) for L, h in rule + ctl}}
    print(json.dumps(rec), flush=True)
    if args.dry:
        return
    mpath = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(mpath.read_text())
    x_build.alog("0.8b", "q08_alog_rule4", rule, manifest, mpath, base)
    x_build.alog("0.8b", "q08_alog_rulectl4", ctl, manifest, mpath, base)
    if args.out:
        out = require_output(args.out)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run.json", {**rec, "status": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
