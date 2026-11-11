#!/usr/bin/env python3
"""FP4 analysis (the project log FP4 registration). CPU.
Formation indicator of one continuation x (512 tokens; an early stop counts as no formation): 1 if some period
q in 1..256 has x[i] == x[i - q] for at least 90% of i in [256, 512). Per sample and prefix: mean over 4
continuations. dform = edit - base, paired per sample, all 49 samples pooled (per class descriptive); problem bootstrap
95% CI (2,000, seed 19).
Predictions:
  FP4-P1 (formation at a moderate dose): dform_k32(A0) point <= -0.10 and CI upper < 0.
  FP4-P2 (stronger at sp4): dform_sp4(A0) <= dform_k32(A0) (points) and CI upper < 0.
  FP4-P3 (control): dform_ctl4(A0) point >= -0.05.
  FP4-L: "formation" (P1), "formation only at the strong dose" (not P1; sp4 CI upper < 0), "no formation effect"
         (otherwise); " (not head-specific)" appended when P3 fails. A512 is descriptive.
  fp4_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from fp3_cont import select

RUNS = {"base": "runs/fp4/q2b_base", "k32": "runs/fp4/q2b_alog_k32", "sp4": "runs/fp4/q2b_alog_sp4",
        "ctl4": "runs/fp4/q2b_alog_ctl4"}
POS = ("A0", "A512")


def formed(x):
    if len(x) < 512:
        return 0.0
    x = np.asarray(x)
    for q in range(1, 257):
        if np.mean(x[256:512] == x[256 - q:512 - q]) >= 0.9:
            return 1.0
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sel = select()
    n = len(sel)
    Fm = {}
    for k, rel in RUNS.items():
        assert json.loads((RUN_ROOT / rel / "run.json").read_text())["status"] == "complete", rel
        A = np.full((n, len(POS)), np.nan)
        for l in (RUN_ROOT / rel / "continuations.jsonl").read_text().split("\n"):
            if not l:
                continue
            r = json.loads(l)
            assert (sel[r["i"]]["id"], sel[r["i"]]["a"]) == (r["id"], r["a"])
            A[r["i"], POS.index(r["pos"])] = np.mean([formed(o) for o in r["outs"]])
        assert not np.isnan(A).any(), k
        Fm[k] = A
    rng = np.random.default_rng(19)
    boot = lambda d: [float(d.mean()), *[float(x) for x in np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(2000)], [2.5, 97.5])]]
    cls = np.array([s["cls"] for s in sel])
    res = {"rate": {k: {pos: {"all": float(A[:, j].mean()), **{c: float(A[cls == c, j].mean()) for c in ("short", "mid")}}
                        for j, pos in enumerate(POS)} for k, A in Fm.items()},
           "dform": {k: {pos: boot(Fm[k][:, j] - Fm["base"][:, j]) for j, pos in enumerate(POS)} for k in ("k32", "sp4", "ctl4")}}
    D = res["dform"]
    pr = {"FP4-P1": D["k32"]["A0"][0] <= -0.10 and D["k32"]["A0"][2] < 0,
          "FP4-P2": D["sp4"]["A0"][0] <= D["k32"]["A0"][0] and D["sp4"]["A0"][2] < 0,
          "FP4-P3": D["ctl4"]["A0"][0] >= -0.05}
    lab = "formation" if pr["FP4-P1"] else "formation only at the strong dose" if D["sp4"]["A0"][2] < 0 else "no formation effect"
    if not pr["FP4-P3"]:
        lab += " (not head-specific)"
    res["predictions"] = {**{k: "holds" if v else "fails" for k, v in pr.items()}, "FP4-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/fp4_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
