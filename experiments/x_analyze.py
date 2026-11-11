#!/usr/bin/env python3
"""X analysis (the project log X registration): does base-only horizon truncation prevent loops beyond the lineage where the
heads were found? CPU. Per run, per problem: loop share (loopdetect) and accuracy over the run's samples; paired
differences against the same model's base with a problem bootstrap (2,000, seed 7). Unfinished runs -> "untested".
  G (greedy, x_gen.py, n = 1): 2B base / sp4 / ctl4; 4B base / rule4 / rulectl4 / col_hom; 9B base / rule4 / rulectl4
  D (frozen protocol, n = 4): 2B base (s1) / rule4 / rulectl4 (x/m500), with sp4 and ctl4 (s3b) for reference
Predictions:
  Gate: base greedy L >= 0.10 (4B for X-P2, 9B for X-P3); otherwise that prediction is "untestable (no headroom)".
  X-P0 (anchor, 2B greedy): dL(sp4) CI upper < 0 and dL(sp4) <= dL(ctl4) - 0.05.
  X-P1 (rule within lineage, 2B frozen protocol): dL(rule4) CI upper < 0, dL(rule4) <= dL(rulectl4) - 0.05, and
        dacc(rule4) CI lower > 0.
  X-P2 (rule in the second lineage, 4B greedy): dL(rule4) CI upper < 0 and dL(rule4) <= dL(rulectl4) - 0.05.
  X-P2b (secondary, 4B greedy): dacc(rule4) CI lower > 0.
  X-P3 (coordinates within the second lineage, 9B greedy, 4B rule indices): as X-P2 for 9B.
  X-P4 (escape limit, exploratory, 4B greedy): dacc(col_hom) CI lower <= 0 (no reliable accuracy gain).
  X-L: "rule generalizes across lineages" (P1, P2, P3); "rule generalizes, 4B->9B coordinates fail" (P1, P2, not P3);
       "rule within the first lineage only" (P1, not P2); "rule fails within lineage" (not P1);
       "no headroom in the second lineage" (4B gate fails).
  Descriptive: G_excl_rule_problems repeats the 4B/9B contrasts without the problems of the 4B rule's loop samples.
  x_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from t98_analyze import load

G = {"2b": {"base": "x/g/q2b_base", "sp4": "x/g/q2b_alog_sp4", "ctl4": "x/g/q2b_alog_ctl4"},
     "4b": {"base": "x/g/q4b_base", "rule4": "x/g/q4b_alog_rule4", "rulectl4": "x/g/q4b_alog_rulectl4", "col_hom": "x/g/q4b_col_hom"},
     "9b": {"base": "x/g/q9b_base", "rule4": "x/g/q9b_alog_rule4", "rulectl4": "x/g/q9b_alog_rulectl4"}}
D = {"2b": {"base": "s1/m500/q2b_base", "sp4": "s3b/m500/q2b_alog_sp4", "ctl4": "s3b/m500/q2b_alog_ctl4",
            "rule4": "x/m500/q2b_alog_rule4", "rulectl4": "x/m500/q2b_alog_rulectl4"}}
NB = 2000


def done(rel):
    p = RUN_ROOT / "runs" / rel / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "complete"


def family(runs, rng, unf, excl=()):
    have = {k: v for k, v in runs.items() if done(v)}
    unf += [v for k, v in runs.items() if k not in have]
    if "base" not in have:
        return {}
    R = {k: load("runs/" + v) for k, v in have.items()}
    probs = [p for p in sorted(R["base"]) if p not in set(excl)]
    out = {}
    per = {}
    for k in R:
        assert sorted(R[k]) == sorted(R["base"]), k
        per[k] = {f: np.array([np.mean([s[f] for s in R[k][p].values()]) for p in probs]) for f in ("looped", "correct", "cut")}
        out[k] = {"L": float(per[k]["looped"].mean()), "acc": float(per[k]["correct"].mean()), "cut": float(per[k]["cut"].mean()),
                  "n_samples": int(sum(len(R[k][p]) for p in probs))}
    for k in R:
        if k == "base":
            continue
        for f in ("looped", "correct"):
            d = per[k][f] - per["base"][f]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)]
            out[k]["d" + ("L" if f == "looped" else "acc")] = [float(d.mean()), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    unf = []
    res = {"G": {f: family(r, rng, unf) for f, r in G.items()}, "D": {f: family(r, rng, unf) for f, r in D.items()}}
    res["unfinished"] = unf
    for f in ("4b", "9b"):
        p = RUN_ROOT / f"runs/x/f3/{f}/run.json"
        if p.exists() and json.loads(p.read_text()).get("status") == "complete":
            r = json.loads(p.read_text())
            res[f"rule_{f}"] = {"top10": r["top10"], "window": r.get("window"), "n_samples": len(r["samples"])}
    if "rule_4b" in res:  # descriptive: 4B/9B contrasts without the problems whose base loops chose the heads
        ex = [s[0] for s in json.loads((RUN_ROOT / "runs/x/f3/4b/run.json").read_text())["samples"]]
        res["G_excl_rule_problems"] = {f: family(G[f], np.random.default_rng(8), [], ex) for f in ("4b", "9b")}
    g, d = res["G"], res["D"]

    def contrast(fam, e, c, tab):
        if e not in tab.get(fam, {}) or c not in tab.get(fam, {}):
            return None
        return tab[fam][e]["dL"][2] < 0 and tab[fam][e]["dL"][0] <= tab[fam][c]["dL"][0] - 0.05

    gate = {f: (g[f]["base"]["L"] >= 0.10 if "base" in g.get(f, {}) else None) for f in ("4b", "9b")}
    res["gate"] = gate
    pr = {"X-P0": contrast("2b", "sp4", "ctl4", g)}
    p1 = contrast("2b", "rule4", "rulectl4", d)
    pr["X-P1"] = None if p1 is None else (p1 and d["2b"]["rule4"]["dacc"][1] > 0)
    for key, fam in (("X-P2", "4b"), ("X-P3", "9b")):
        pr[key] = "untestable" if gate[fam] is False else contrast(fam, "rule4", "rulectl4", g)
    pr["X-P2b"] = (g["4b"]["rule4"]["dacc"][1] > 0) if "rule4" in g.get("4b", {}) else None
    pr["X-P4"] = (g["4b"]["col_hom"]["dacc"][1] <= 0) if "col_hom" in g.get("4b", {}) else None
    if gate["4b"] is False:
        lab = "no headroom in the second lineage"
    elif None in (pr["X-P1"], pr["X-P2"], pr["X-P3"]):
        lab = "incomplete"
    elif not pr["X-P1"]:
        lab = "rule fails within lineage"
    elif not pr["X-P2"]:
        lab = "rule within the first lineage only"
    elif pr["X-P3"] is True:
        lab = "rule generalizes across lineages"
    else:
        lab = "rule generalizes, 4B->9B coordinates fail"
    hs = lambda v: "untested" if v is None else v if isinstance(v, str) else ("holds" if v else "fails")
    res["predictions"] = {**{k: hs(v) for k, v in pr.items()}, "X-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/x_analysis.json"), res)
    brief = {t: {f: {k: {kk: v[kk] for kk in ("L", "acc", "dL", "dacc") if kk in v} for k, v in fam.items()}
                 for f, fam in res[t].items()} for t in ("G", "D")}
    print(json.dumps({"predictions": res["predictions"], "gate": gate, "unfinished": unf, **brief}, indent=1))


if __name__ == "__main__":
    main()
