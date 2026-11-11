#!/usr/bin/env python3
"""FP2 analysis (the project log FP2 registration). CPU.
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

RUNS = {"base": "runs/fp2/q2b_base", "sp4": "runs/fp2/q2b_alog_sp4", "ctl4": "runs/fp2/q2b_alog_ctl4"}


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
            for e in ("sp4", "ctl4"):
                d = np.array([F[e][(i, pos)] - F["base"][(i, pos)] for i in idx])
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                res["dfid"][f"{e}_{pos}_{cls}"] = [float(d.mean()), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
    D = res["dfid"]

    def split(pos):
        s, l = D[f"sp4_{pos}_short"], D[f"sp4_{pos}_long"]
        return s[2] < 0 and s[0] <= -0.10 and s[0] <= l[0] - 0.05
    pr = {"FP2-P1": split("M"), "FP2-P2": split("F"),
          "FP2-P3": D["ctl4_M_short"][0] > -0.05 and D["ctl4_F_short"][0] > -0.05}
    lab = {(True, True): "maintenance and entry", (True, False): "maintenance", (False, True): "entry",
           (False, False): "neither: acts before the first cycle"}[(pr["FP2-P1"], pr["FP2-P2"])]
    if not pr["FP2-P3"]:
        lab += " (not head-specific)"
    res["predictions"] = {**{k: "holds" if v else "fails" for k, v in pr.items()}, "FP2-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/fp2_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
