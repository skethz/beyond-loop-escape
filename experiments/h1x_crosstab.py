#!/usr/bin/env python3
"""H1X (post hoc, descriptive; the project log "H1X"): loop x cap joint distribution on the finished H1 runs. CPU, no generation.
Requested in review: P(loop) rose and P(cap) fell for the 4B rule on
OlympiadBench, and the marginals alone do not say which cells moved.
Per arm: counts of (looped, capped) cells over all samples, P(cap | loop), P(cap | no loop), accuracy per cell, and the
transition of each (problem, sample) between base and arm (same seed index; descriptive, the samples are not paired
draws). Loops: t98_analyze.load (the registered H1 detector). Capped: generation finish_reason == "length".
Problem-bootstrap 95% CI (2,000, seed 31) for the arm-minus-base change in P(cap & no loop) and P(cap & loop).
  h1x_crosstab.py --out FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, write_json
from t98_analyze import load
from h1_analyze import R


def finishes(rel):
    out = {}
    for line in (RUN_ROOT / "runs" / rel / "generations.jsonl").open():
        d = json.loads(line)
        out[(d["id"], d["sample"])] = d["finish_reason"] == "length"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(31)
    res = {}
    for f, runs in R.items():
        G = {k: load("runs/" + v) for k, v in runs.items()}
        F = {k: finishes(v) for k, v in runs.items()}
        probs = sorted(G["base"])
        per = {}
        res[f] = {}
        for k in G:
            cells = {(a, b): [0, 0] for a in (0, 1) for b in (0, 1)}  # (looped, capped) -> [n, correct]
            pc_nl, pc_l = [], []
            for p in probs:
                s_nl = s_l = 0
                for sid, s in G[k][p].items():
                    cap = F[k].get((p, sid))
                    if cap is None:
                        cap = F[k][(p, int(sid))] if not isinstance(sid, int) else F[k][(str(p), sid)]
                    key = (int(bool(s["looped"])), int(cap))
                    cells[key][0] += 1
                    cells[key][1] += int(bool(s["correct"]))
                    s_nl += key == (0, 1)
                    s_l += key == (1, 1)
                n_s = len(G[k][p])
                pc_nl.append(s_nl / n_s)
                pc_l.append(s_l / n_s)
            per[k] = (np.array(pc_nl), np.array(pc_l))
            n = sum(c[0] for c in cells.values())
            o = {f"loop{a}_cap{b}": {"share": c[0] / n, "n": c[0], "acc": (c[1] / c[0]) if c[0] else None}
                 for (a, b), c in cells.items()}
            nl = cells[(1, 0)][0] + cells[(1, 1)][0]
            nn = cells[(0, 0)][0] + cells[(0, 1)][0]
            o["P_cap_given_loop"] = cells[(1, 1)][0] / nl if nl else None
            o["P_cap_given_noloop"] = cells[(0, 1)][0] / nn if nn else None
            o["n"] = n
            res[f][k] = o
        boot = lambda d: [float(d.mean()), *[float(x) for x in np.percentile(
            [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])]]
        for k in G:
            if k != "base":
                res[f][k]["d_cap_noloop"] = boot(per[k][0] - per["base"][0])
                res[f][k]["d_cap_loop"] = boot(per[k][1] - per["base"][1])
    write_json(args.out, res)
    for f in res:
        for k, o in res[f].items():
            print(f, k, {kk: (round(v["share"], 3), v["n"], None if v["acc"] is None else round(v["acc"], 3))
                         for kk, v in o.items() if kk.startswith("loop")},
                  "P(cap|L)", None if o["P_cap_given_loop"] is None else round(o["P_cap_given_loop"], 3),
                  "P(cap|noL)", round(o["P_cap_given_noloop"], 3),
                  "d_cap_noloop", [round(x, 3) for x in o.get("d_cap_noloop", [])],
                  "d_cap_loop", [round(x, 3) for x in o.get("d_cap_loop", [])])


if __name__ == "__main__":
    main()
