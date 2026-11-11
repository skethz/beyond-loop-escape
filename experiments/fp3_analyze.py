#!/usr/bin/env python3
"""FP3 analysis (the project log FP3 registration). CPU. Copy fidelity as in fp2_analyze.fid, per sample and cycle count c
(mean over 4 continuations). Growth g = fid(c = 8) - fid(c = 1) per sample; contrasts paired per sample over all 64
samples (short and mid pooled; per-class values descriptive); problem-bootstrap 95% CI (2,000, seed 17).
Predictions:
  FP3-P1 (self-reinforcement in base): g_base CI lower > 0.
  FP3-P2 (sp4 removes it): g_sp4 - g_base point <= -0.10 and CI upper < 0.
  FP3-P3 (graded): g_sp4 < g_k32 < g_base (points).
  FP3-P4 (control): g_ctl4 - g_base point >= -0.05.
  FP3-L: "self-reinforcement carried by the sp heads" (P1, P2), + " (graded)" if P3, + " (not head-specific)" if P4
         fails; "sp heads lower fidelity without removing self-reinforcement" (P1, not P2); "no self-reinforcement in
         base" (not P1).
  fp3_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from fp2_analyze import fid
from fp3_cont import CS, select

RUNS = {"base": "runs/fp3/q2b_base", "k32": "runs/fp3/q2b_alog_k32", "sp4": "runs/fp3/q2b_alog_sp4",
        "ctl4": "runs/fp3/q2b_alog_ctl4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sel = select()
    n = len(sel)
    Fd = {}
    for k, rel in RUNS.items():
        assert json.loads((RUN_ROOT / rel / "run.json").read_text())["status"] == "complete", rel
        A = np.full((n, len(CS)), np.nan)
        for l in (RUN_ROOT / rel / "continuations.jsonl").read_text().split("\n"):
            if not l:
                continue
            r = json.loads(l)
            s = sel[r["i"]]
            assert (s["id"], s["p"], s["t"], s["a"]) == (r["id"], r["p"], r["t"], r["a"])
            A[r["i"], CS.index(r["pos"])] = fid(s["ids"][:r["end"]], r["outs"], r["p"])
        assert not np.isnan(A).any(), k
        Fd[k] = A
    rng = np.random.default_rng(17)
    boot = lambda d: [float(d.mean()), *[float(x) for x in np.percentile([d[rng.integers(0, n, n)].mean() for _ in range(2000)], [2.5, 97.5])]]
    g = {k: A[:, -1] - A[:, 0] for k, A in Fd.items()}
    cls = np.array([s["cls"] for s in sel])
    res = {"cs": list(CS), "curve": {k: {c: A[cls == c].mean(0).tolist() for c in ("short", "mid")} for k, A in Fd.items()},
           "g": {k: boot(v) for k, v in g.items()}, "g_vs_base": {k: boot(g[k] - g["base"]) for k in ("k32", "sp4", "ctl4")},
           "g_by_class": {k: {c: float(v[cls == c].mean()) for c in ("short", "mid")} for k, v in g.items()}}
    G, V = res["g"], res["g_vs_base"]
    pr = {"FP3-P1": G["base"][1] > 0, "FP3-P2": V["sp4"][0] <= -0.10 and V["sp4"][2] < 0,
          "FP3-P3": G["sp4"][0] < G["k32"][0] < G["base"][0], "FP3-P4": V["ctl4"][0] >= -0.05}
    if not pr["FP3-P1"]:
        lab = "no self-reinforcement in base"
    elif not pr["FP3-P2"]:
        lab = "sp heads lower fidelity without removing self-reinforcement"
    else:
        lab = "self-reinforcement carried by the sp heads" + (" (graded)" if pr["FP3-P3"] else "") + \
              ("" if pr["FP3-P4"] else " (not head-specific)")
    res["predictions"] = {**{k: "holds" if v else "fails" for k, v in pr.items()}, "FP3-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/fp3_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
