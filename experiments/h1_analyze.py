#!/usr/bin/env python3
"""H1 analysis (the project log H1 registration): held-out OlympiadBench under the frozen protocol, frozen checkpoints. CPU.
Runs: mathset.py --data olympiad (n = 4, 674 problems). Bases from S1y; R3 (escape) from T97; edits in runs/h1/olympiad.
Per problem: loop share (loopdetect) and accuracy over 4 samples; paired differences against the same model's base;
problem bootstrap 95% CI (2,000, seed 29). Unfinished runs -> "untested".
Predictions:
  H1-P1 (4B rule): dL(rule4) CI upper < 0, dacc(rule4) CI lower > 0, dacc(rule4) - dacc(rulectl4) >= 0.02.
  H1-P2 (2B prevention vs escape): dacc(sp4) CI lower > 0 and [acc(sp4) - acc(R3)] per problem CI lower > 0.
  H1-P3 (9B, 4B rule indices): as H1-P1 for 9B.
  H1-P4 (2B rule): dL(rule4) CI upper < 0 and dacc(rule4) CI lower > 0.
  H1-L: "holdout confirms horizon truncation" (P1, P2); "4B rule confirms, 2B head-to-head fails" (P1 only);
        "2B confirms, 4B rule fails" (P2 only); "holdout fails" (neither).
  h1_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from t98_analyze import load

R = {"2b": {"base": "s1y/olympiad/q2b", "sp4": "h1/olympiad/q2b_alog_sp4", "rule4": "h1/olympiad/q2b_alog_rule4",
            "R3": "t97/olympiad/q2b_col_r3_s-24"},
     "4b": {"base": "s1y/olympiad/q4b", "rule4": "h1/olympiad/q4b_alog_rule4", "rulectl4": "h1/olympiad/q4b_alog_rulectl4"},
     "9b": {"base": "s1y/olympiad/q9b", "rule4": "h1/olympiad/q9b_alog_rule4", "rulectl4": "h1/olympiad/q9b_alog_rulectl4"}}


def done(rel):
    p = RUN_ROOT / "runs" / rel / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "complete"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rng = np.random.default_rng(29)
    res, unf, per = {}, [], {}
    for f, runs in R.items():
        have = {k: v for k, v in runs.items() if done(v)}
        unf += [v for k, v in runs.items() if k not in have]
        if "base" not in have:
            continue
        G = {k: load("runs/" + v) for k, v in have.items()}
        probs = sorted(G["base"])
        per[f] = {}
        out = {}
        for k in G:
            assert sorted(G[k]) == probs, k
            per[f][k] = {x: np.array([np.mean([s[x] for s in G[k][p].values()]) for p in probs]) for x in ("looped", "correct")}
            out[k] = {"L": float(per[f][k]["looped"].mean()), "acc": float(per[f][k]["correct"].mean())}
        boot = lambda d: [float(d.mean()), *[float(x) for x in np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])]]
        for k in G:
            if k != "base":
                out[k]["dL"] = boot(per[f][k]["looped"] - per[f]["base"]["looped"])
                out[k]["dacc"] = boot(per[f][k]["correct"] - per[f]["base"]["correct"])
        if "sp4" in G and "R3" in G:
            out["sp4_minus_R3_acc"] = boot(per[f]["sp4"]["correct"] - per[f]["R3"]["correct"])
        res[f] = out
    res["unfinished"] = unf

    def rule(f):
        o = res.get(f, {})
        if "rule4" not in o or "rulectl4" not in o:
            return None
        return o["rule4"]["dL"][2] < 0 and o["rule4"]["dacc"][1] > 0 and o["rule4"]["dacc"][0] - o["rulectl4"]["dacc"][0] >= 0.02
    o2 = res.get("2b", {})
    pr = {"H1-P1": rule("4b"),
          "H1-P2": (o2["sp4"]["dacc"][1] > 0 and o2["sp4_minus_R3_acc"][1] > 0) if "sp4_minus_R3_acc" in o2 else None,
          "H1-P3": rule("9b"),
          "H1-P4": (o2["rule4"]["dL"][2] < 0 and o2["rule4"]["dacc"][1] > 0) if "rule4" in o2 else None}
    if pr["H1-P1"] is None or pr["H1-P2"] is None:
        lab = "incomplete"
    else:
        lab = {(True, True): "holdout confirms horizon truncation", (True, False): "4B rule confirms, 2B head-to-head fails",
               (False, True): "2B confirms, 4B rule fails", (False, False): "holdout fails"}[(pr["H1-P1"], pr["H1-P2"])]
    hs = lambda v: "untested" if v is None else ("holds" if v else "fails")
    res["predictions"] = {**{k: hs(v) for k, v in pr.items()}, "H1-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/h1_analysis.json"), res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
