#!/usr/bin/env python3
"""T98 stage B analysis (the project log): on 2B MATH-500, does carrying R3's write vector on a more loop-selective neuron keep
the gain on loop-prone problems with less premature exit on loop-free ones? CPU.

Runs (math500.py, n = 4 per problem): base runs/s1/m500/q2b_base; R3 runs/t92/m500/q2b_col_r3_s-24 (L19 n867, g 2.35);
HIGH runs/t98/m500/q2b_t98_high_L12n740 (g 10.46); MID runs/t98/m500/q2b_t98_mid_L12n3617 (g 4.09). Every edit carries
r3 with R3's mean loop write (t98_probe.py). LOW (L12 n5755, g 1.06) is not generated: its stage-A2 profile breaks 90% of
loop and control positions alike (global disruption), so its generation would only measure a broken model.
Per run: L, plain accuracy, cut share (all samples; differences vs base with a problem bootstrap, 2000 draws, seed 98).
Split-half strata exactly as T92-S (t92s_analyze.py): H / M / Z from base samples 0, 1; delta_X(S) on samples 2, 3.
Premature exit (Z stratum, half B, non-looped samples that closed): median thinking length and accuracy.
Predictions (fixed after stage A2, teacher-forced, and before any stage-B generation):
  T98-P1 (selectivity cuts the loop-free cost): delta_HIGH(Z) >= delta_MID(Z) + 0.03.
  T98-P2 (no premature exit): delta_HIGH(Z) >= -0.02 and HIGH's Z median thinking (non-looped, closed, half B) >= 0.9 x
         the base's.
  T98-P3 (the loop-prone gain is kept): delta_HIGH(H) >= +0.05 with the lower 95% bound > 0.
  T98-P4 (net transfer): acc(HIGH) - acc(base) >= +0.02 (all four samples).
  T98-L: "selectivity enables transfer" if P1, P3 and P4; "selectivity reduces harm" if P1 without P4;
         "no selectivity effect" if not P1.
  t98_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from loopdetect import detect, think_end

CLOSE = 248069
RUNS = {"base": "runs/s1/m500/q2b_base", "R3": "runs/t92/m500/q2b_col_r3_s-24",
        "HIGH": "runs/t98/m500/q2b_t98_high_L12n740", "MID": "runs/t98/m500/q2b_t98_mid_L12n3617"}
EDITS = ["R3", "HIGH", "MID"]
A, B = (0, 1), (2, 3)


def load(rel):
    assert json.loads((RUN_ROOT / rel / "run.json").read_text())["status"] == "complete", rel
    by = {}
    for l in (RUN_ROOT / rel / "generations.jsonl").read_text().split("\n"):
        if not l:
            continue
        r = json.loads(l)
        ids = r["token_ids"]
        te = think_end(ids, CLOSE)
        by.setdefault(r["id"], {})[int(r["sample"])] = {"looped": detect(ids, te) is not None, "correct": bool(r.get("correct")),
                                                        "cut": r["finish_reason"] == "length", "closed": te < len(ids), "te": te}
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    G = {k: load(v) for k, v in RUNS.items()}
    probs = sorted(G["base"])
    for k in G:
        assert sorted(G[k]) == probs and all(sorted(G[k][p]) == [0, 1, 2, 3] for p in probs), k
    rng = np.random.default_rng(98)
    res = {"runs": {}, "vs_base": {}, "strata": {}, "premature": {}}
    per = {k: {f: np.array([np.mean([G[k][p][s][f] for s in range(4)]) for p in probs]) for f in ("looped", "correct", "cut")}
           for k in G}
    for k in G:
        res["runs"][k] = {"L": float(per[k]["looped"].mean()), "acc": float(per[k]["correct"].mean()), "cut": float(per[k]["cut"].mean())}
    for k in EDITS:
        e = {}
        for f in ("looped", "correct", "cut"):
            d = per[k][f] - per["base"][f]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            e[f] = [float(d.mean()), *[float(v) for v in np.percentile(bs, [2.5, 97.5])]]
        res["vs_base"][k] = e
    kA = {p: sum(G["base"][p][s]["looped"] for s in A) for p in probs}
    strata = {"H": [p for p in probs if kA[p] == 2], "M": [p for p in probs if kA[p] == 1], "Z": [p for p in probs if kA[p] == 0]}
    f = lambda k, p, j: np.mean([G[k][p][s][j] for s in B])
    for sn, ps in strata.items():
        e = {"n": len(ps), "base_B": {"acc": float(np.mean([f("base", p, "correct") for p in ps])),
                                      "looped": float(np.mean([f("base", p, "looped") for p in ps]))}}
        for k in EDITS:
            d = np.array([f(k, p, "correct") - f("base", p, "correct") for p in ps])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            e[k] = {"delta": float(d.mean()), "ci95": [float(v) for v in np.percentile(bs, [2.5, 97.5])],
                    "looped_B": float(np.mean([f(k, p, "looped") for p in ps]))}
        res["strata"][sn] = e
    for k in ["base"] + EDITS:
        xs = [G[k][p][s] for p in strata["Z"] for s in B]
        cl = [x for x in xs if not x["looped"] and x["closed"]]
        res["premature"][k] = {"n_closed_nonlooped": len(cl), "median_think": float(np.median([x["te"] for x in cl])),
                               "acc_closed_nonlooped": float(np.mean([x["correct"] for x in cl]))}
    S = res["strata"]
    dl = lambda k, s: S[s][k]["delta"]
    pm = res["premature"]
    p1 = dl("HIGH", "Z") >= dl("MID", "Z") + 0.03
    p2 = dl("HIGH", "Z") >= -0.02 and pm["HIGH"]["median_think"] >= 0.9 * pm["base"]["median_think"]
    p3 = dl("HIGH", "H") >= 0.05 and S["H"]["HIGH"]["ci95"][0] > 0
    p4 = res["vs_base"]["HIGH"]["correct"][0] >= 0.02
    hs = lambda v: "holds" if v else "fails"
    res["predictions"] = {"T98-P1": hs(p1), "T98-P2": hs(p2), "T98-P3": hs(p3), "T98-P4": hs(p4),
                          "T98-L": "selectivity enables transfer" if p1 and p3 and p4 else
                          "selectivity reduces harm" if p1 else "no selectivity effect"}
    write_json(require_output(args.out or RUN_ROOT / "results/t98_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
