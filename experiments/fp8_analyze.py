#!/usr/bin/env python3
"""FP8 analysis (the project log FP8 registration). CPU. For the FP7 copy heads (runs/fp7/rule copy4), the summed induction
attention per sample (attn.npz from fp8_attn.py) under each model; ratio = mean over samples of edit / base (paired per
sample), problem-bootstrap 95% CI (2,000, seed 37), per class (short, long).
Predictions:
  FP8-P1: short class, sp4 ratio <= 0.8 and CI upper < 1.
  FP8-P2: short class, ctl4 ratio >= 0.95 (point).
  FP8-P3: long class, sp4 ratio >= 0.9 (point).
  FP8-L: "GDN memory feeds attention copying" (P1, P2); "not head-specific" (P1, not P2); "parallel paths" (not P1).
  k32 is descriptive.
  fp8_analyze.py [--out FILE]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json

RUNS = {"base": "runs/fp8/q2b_base", "sp4": "runs/fp8/q2b_alog_sp4", "ctl4": "runs/fp8/q2b_alog_ctl4", "k32": "runs/fp8/q2b_alog_k32"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    heads = json.loads((RUN_ROOT / "runs/fp7/rule/run.json").read_text())["copy4"]
    Z = {}
    for k, rel in RUNS.items():
        assert json.loads((RUN_ROOT / rel / "run.json").read_text())["status"] == "complete", rel
        Z[k] = np.load(RUN_ROOT / rel / "attn.npz")
    full = list(Z["base"]["full"])
    idx = [(full.index(int(a)), int(b)) for a, b in (re.fullmatch(r"L(\d+)H(\d+)", h).groups() for h in heads)]
    rng = np.random.default_rng(37)
    res = {"heads": heads, "base_sum": {}, "ratio": {}}
    for c in ("short", "long"):
        tot = {k: np.array([sum(z[f"score_{c}"][n][l, h] for l, h in idx) for n in range(len(z[f"score_{c}"]))]) for k, z in Z.items()}
        res["base_sum"][c] = float(tot["base"].mean())
        for k in ("sp4", "ctl4", "k32"):
            r = tot[k] / tot["base"]
            bs = [r[rng.integers(0, len(r), len(r))].mean() for _ in range(2000)]
            res["ratio"][f"{k}_{c}"] = [float(r.mean()), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
    R = res["ratio"]
    pr = {"FP8-P1": R["sp4_short"][0] <= 0.8 and R["sp4_short"][2] < 1, "FP8-P2": R["ctl4_short"][0] >= 0.95,
          "FP8-P3": R["sp4_long"][0] >= 0.9}
    lab = "GDN memory feeds attention copying" if pr["FP8-P1"] and pr["FP8-P2"] else \
        "not head-specific" if pr["FP8-P1"] else "parallel paths"
    res["predictions"] = {**{k: "holds" if v else "fails" for k, v in pr.items()}, "FP8-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/fp8_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
