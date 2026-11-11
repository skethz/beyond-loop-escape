#!/usr/bin/env python3
"""FP7 analysis (the project log FP7 registration). CPU. fp2_analyze.py with the FP7 runs (copy4, ctlcopy4 continuations from
the FP2 prefixes, fp2_cont.py) against FP2's base; FP2's sp4 is reported alongside. fp2_analyze docstring follows.
FP2 analysis (the project log FP2 registration). CPU.
Copy fidelity of one continuation: over its 128 positions i (after the prefix; a position after an early stop counts as
0), the share with seq[i] == seq[i - p]. Per sample and prefix (F, M): mean over the 4 continuations. dfid = fid(edit)
- fid(base), paired per sample; mean and problem-bootstrap 95% CI (2,000, seed 13) within each class (short p < 64,
long p >= 1024).
Predictions (sp4 unless stated):
  FP2-P1 (maintenance): dfid_M(short) CI upper < 0, point <= -0.10, and <= dfid_M(long) - 0.05.
  FP2-P2 (entry):       dfid_F(short) CI upper < 0, point <= -0.10, and <= dfid_F(long) - 0.05.
  FP2-P3 (control):     ctl4 dfid_M(short) > -0.05 and ctl4 dfid_F(short) > -0.05 (points).
  FP2-L: "maintenance and entry" (P1, P2), "maintenance" (P1 only), "entry" (P2 only), "neither: acts before the
         first cycle" (neither); " (not head-specific)" appended when P3 fails.
  fp2_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from fp2_cont import NTOK, select

RUNS = {"base": "runs/fp2/q2b_base", "sp4": "runs/fp2/q2b_alog_sp4", "copy4": "runs/fp7/q2b_attn_copy4",
        "ctlcopy4": "runs/fp7/q2b_attn_ctlcopy4"}


def fid(prefix, outs, p):
    v = []
    for o in outs:
        seq = list(prefix) + list(o) + [-1] * (NTOK - len(o))
        n0 = len(prefix)
        v.append(np.mean([seq[i] == seq[i - p] and seq[i] != -1 for i in range(n0, n0 + NTOK)]))
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sel = select()
    F = {}
    for k, rel in RUNS.items():
        assert json.loads((RUN_ROOT / rel / "run.json").read_text())["status"] == "complete", rel
        rows = [json.loads(l) for l in (RUN_ROOT / rel / "continuations.jsonl").read_text().split("\n") if l]
        F[k] = {}
        for r in rows:
            s = sel[r["i"]]
            assert (s["id"], s["p"], s["t"], s["a"]) == (r["id"], r["p"], r["t"], r["a"])
            F[k][(r["i"], r["pos"])] = fid(s["ids"][:r["end"]], r["outs"], r["p"])
    rng = np.random.default_rng(13)
    res = {"base_fid": {}, "dfid": {}, "n": {}}
    for cls in ("short", "long"):
        idx = [i for i, s in enumerate(sel) if s["cls"] == cls]
        res["n"][cls] = len(idx)
        res["cycles_at_t"] = res.get("cycles_at_t", {})
        res["cycles_at_t"][cls] = float(np.median([(sel[i]["t"] - sel[i]["a"]) / sel[i]["p"] for i in idx]))
        for pos in ("F", "M"):
            res["base_fid"][f"{pos}_{cls}"] = float(np.mean([F["base"][(i, pos)] for i in idx]))
            for e in ("sp4", "copy4", "ctlcopy4"):
                d = np.array([F[e][(i, pos)] - F["base"][(i, pos)] for i in idx])
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                res["dfid"][f"{e}_{pos}_{cls}"] = [float(d.mean()), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
    D = res["dfid"]

    c = lambda pos, cls: D[f"copy4_{pos}_{cls}"]
    pr = {"FP7-P1": c("M", "long")[2] < 0 and c("M", "long")[0] <= -0.10,
          "FP7-P2": abs(c("M", "long")[0]) > abs(c("M", "short")[0]),
          "FP7-P3": D["ctlcopy4_M_long"][0] > -0.05,
          "FP7-P4": c("F", "long")[2] < 0 and c("F", "long")[0] <= -0.10}
    if pr["FP7-P1"] and pr["FP7-P2"] and pr["FP7-P3"]:
        lab = "double dissociation"
    elif pr["FP7-P1"] and pr["FP7-P3"]:
        lab = "copy heads serve both"
    elif pr["FP7-P1"]:
        lab = "long-loop effect not head-specific"
    else:
        lab = "long loops not carried by the selected copy heads"
    res["predictions"] = {**{k: "holds" if v else "fails" for k, v in pr.items()}, "FP7-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/fp7_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
