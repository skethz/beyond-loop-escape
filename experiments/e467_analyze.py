#!/usr/bin/env python3
"""E4c + E6 + E7 (the project log "E4c + E6 + E7 registration", written before any E4c/E6/E7 generation). CPU.

Per run (t98_analyze.load): per sample looped (loopdetect over thinking), correct, cut (finish_reason length); per
problem the mean over its 4 samples. Paired changes from the base and paired arm contrasts are problem-level; problem
bootstrap 2,000 with one index matrix per family (seeds: E4c 64, E6 65, E7 66). Values are fractions (x100 = pp).
CB (cap-and-box forcing): MATH-500 via e3_analyze.cb_table, OlympiadBench via hcb_analyze.load_cb (stage-0 grade checks
as there). d_cb = CB accuracy(arm) - CB accuracy(base), labelled "beyond forcing" (CI lower > 0), "below forcing"
(CI upper < 0) or "within forcing".

E4c  harm where loops are rare: 4B and 9B, frozen protocol (math500.py) MATH-500; base s1/m500/q{4b,9b}_base.
     E4c-P1 (per size)  dacc(rule4) CI lower >= -0.02.
     Wording: holds at both sizes -> "under the frozen protocol, where 4B and 9B rarely loop, the rule costs no more
     than 2 points"; fails at a size -> report the cost at that size in sec 6 and Limitations.
E6   2B OlympiadBench control arms (mathset.py --data olympiad; CB cb3.py); base s1y/olympiad/q2b.
     E6-P1  dacc(rule4) - dacc(rulectl4) CI lower > 0.     E6-P2  dacc(sp4) - dacc(ctl4) CI lower > 0.
     E6-P3  dacc(rulectl4) <= 0.5 * dacc(rule4) (point estimates).
     Wording: P1 and P3 -> "on held-out OlympiadBench at 2B, matched control heads gain at most half"; P1 only ->
     "matched control heads gain less"; P1 fails -> "at 2B on OlympiadBench the rule is not distinguishable from its
     matched controls". Either way the Limits sentence "H1 has no 2B control arm" is replaced.
E7   0.8B, frozen protocol MATH-500; base m500/original; reference sp_p50 (m500/sp_p50).
     E7-P1  dacc(rule4) CI lower > 0 and dL(rule4) CI upper < 0.     E7-P2  dacc(rule4) - dacc(rulectl4) CI lower > 0.
     Wording: P1 and P2 -> "the base-only rule also works in the original 0.8B model"; P1 only -> "...but not
     specifically"; P1 fails -> "the rule does not reproduce the editor's effect at 0.8B".
Descriptive: every arm's L, acc, cut; dL, dacc, dcut; d_cb and labels; E7 rule4 - sp_p50.
A prediction is "untested" while any run it needs is incomplete.
  e467_analyze.py [--out FILE] [--selftest]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, write_json

RUNS = RUN_ROOT / "runs"
NB = 2000
SEED = {"e4c": 64, "e6": 65, "e7": 66}
E4C = {s: {"base": f"s1/m500/q{s}_base", "rule4": f"e4c/m500/q{s}_alog_rule4", "rulectl4": f"e4c/m500/q{s}_alog_rulectl4"}
       for s in ("4b", "9b")}
E6 = {"base": "s1y/olympiad/q2b", "sp4": "h1/olympiad/q2b_alog_sp4", "rule4": "h1/olympiad/q2b_alog_rule4",
      "ctl4": "e6/olympiad/q2b_alog_ctl4", "rulectl4": "e6/olympiad/q2b_alog_rulectl4"}
E6CB = {"base": "s1y/olympiadcb/q2b", "sp4": "hcb/olympiadcb/q2b_alog_sp4", "rule4": "hcb/olympiadcb/q2b_alog_rule4",
        "ctl4": "e6/olympiadcb/q2b_alog_ctl4", "rulectl4": "e6/olympiadcb/q2b_alog_rulectl4"}
E7 = {"base": "m500/original", "sp_p50": "m500/sp_p50", "rule4": "e7/m500/q08_alog_rule4",
      "rulectl4": "e7/m500/q08_alog_rulectl4"}
E7CB = {"base": "m500cb/original", "sp_p50": "m500cb/sp_p50", "rule4": "e7/m500cb/q08_alog_rule4",
        "rulectl4": "e7/m500cb/q08_alog_rulectl4"}


def done(rel):
    p = RUNS / rel / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "complete"


def per_problem(rel):
    from t98_analyze import load
    R = load("runs/" + rel)
    assert all(sorted(v) == [0, 1, 2, 3] for v in R.values()), rel
    return {p: {f: float(np.mean([R[p][s][f] for s in range(4)])) for f in ("looped", "correct", "cut")} for p in R}


def ci(d, idx):
    m = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def label(c):
    return "beyond forcing" if c[1] > 0 else ("below forcing" if c[2] < 0 else "within forcing")


def compare(P, seed, contrasts=(), cb=None):
    """P: {arm: {pid: {looped, correct, cut}}} (must include base); cb: {arm: {pid: CB acc}} or None."""
    pids = sorted(P["base"])
    for k in P:
        assert sorted(P[k]) == pids, k
    idx = np.random.default_rng(seed).integers(0, len(pids), size=(NB, len(pids)))
    A = {k: {f: np.array([P[k][p][f] for p in pids]) for f in ("looped", "correct", "cut")} for k in P}
    out = {"n_problems": len(pids), "arms": {}}
    for k in P:
        out["arms"][k] = {"L": float(A[k]["looped"].mean()), "acc": float(A[k]["correct"].mean()),
                          "cut": float(A[k]["cut"].mean())}
        if k != "base":
            for f, n in (("looped", "dL"), ("correct", "dacc"), ("cut", "dcut")):
                out["arms"][k][n] = ci(A[k][f] - A["base"][f], idx)
    for a, b in contrasts:
        if a in A and b in A:
            out[f"{a}-{b}"] = {"dacc": ci(A[a]["correct"] - A[b]["correct"], idx), "dL": ci(A[a]["looped"] - A[b]["looped"], idx)}
    if cb is not None and "base" in cb:
        out["cb"] = {}
        for k in cb:
            assert sorted(cb[k]) == pids, ("cb", k)
            v = np.array([cb[k][p] for p in pids])
            out["cb"][k] = {"acc": float(v.mean())}
            if k != "base":
                c = ci(v - np.array([cb["base"][p] for p in pids]), idx)
                out["cb"][k].update(d_cb=c, label=label(c))
    return out


def predict(res):
    pr = {}
    for s in ("4b", "9b"):
        r = res["e4c"].get(s, {}).get("arms", {}).get("rule4")
        pr[f"E4c-P1_{s}"] = "untested" if not r or not res["e4c"][s]["complete"] else (
            "holds" if r["dacc"][1] >= -0.02 else "fails")
    e6 = res["e6"]
    if e6.get("complete"):
        a = e6["arms"]
        pr["E6-P1"] = "holds" if e6["rule4-rulectl4"]["dacc"][1] > 0 else "fails"
        pr["E6-P2"] = "holds" if e6["sp4-ctl4"]["dacc"][1] > 0 else "fails"
        pr["E6-P3"] = "holds" if a["rulectl4"]["dacc"][0] <= 0.5 * a["rule4"]["dacc"][0] else "fails"
    else:
        pr.update({"E6-P1": "untested", "E6-P2": "untested", "E6-P3": "untested"})
    e7 = res["e7"]
    if e7.get("complete"):
        r = e7["arms"]["rule4"]
        pr["E7-P1"] = "holds" if r["dacc"][1] > 0 and r["dL"][2] < 0 else "fails"
        pr["E7-P2"] = "holds" if e7["rule4-rulectl4"]["dacc"][1] > 0 else "fails"
    else:
        pr.update({"E7-P1": "untested", "E7-P2": "untested"})
    w = {}
    if "untested" not in (pr["E4c-P1_4b"], pr["E4c-P1_9b"]):
        w["E4c"] = ("under the frozen protocol, where 4B and 9B rarely loop, the rule costs no more than 2 points"
                    if pr["E4c-P1_4b"] == pr["E4c-P1_9b"] == "holds" else "report the cost at the failing size")
    if pr["E6-P1"] != "untested":
        w["E6"] = ("on held-out OlympiadBench at 2B, matched control heads gain at most half" if pr["E6-P1"] == pr["E6-P3"] == "holds"
                   else "matched control heads gain less" if pr["E6-P1"] == "holds"
                   else "at 2B on OlympiadBench the rule is not distinguishable from its matched controls")
    if pr["E7-P1"] != "untested":
        w["E7"] = ("the base-only rule also works in the original 0.8B model" if pr["E7-P1"] == pr["E7-P2"] == "holds"
                   else "the base-only rule also works in the original 0.8B model, but not specifically" if pr["E7-P1"] == "holds"
                   else "the rule does not reproduce the editor's effect at 0.8B")
    return pr, w


def family(runs, seed, contrasts=(), cbruns=None, cbkind=None, flips=None):
    have = {k: v for k, v in runs.items() if done(v)}
    out = {"complete": len(have) == len(runs), "missing": sorted(v for k, v in runs.items() if k not in have)}
    if "base" not in have:
        return out
    cb = None
    if cbruns:
        cbhave = {k: v for k, v in cbruns.items() if done(v) and k in have}
        out["cb_missing"] = sorted(v for k, v in cbruns.items() if k not in cbhave)
        out["complete"] &= not out["cb_missing"]
        if "base" in cbhave:
            if cbkind == "m500":
                from e3_analyze import cb_table
                cb = {k: cb_table(v, runs[k], flips) for k, v in cbhave.items()}
            else:
                from hcb_analyze import load_cb
                cb = {k: {p: x[1] for p, x in load_cb(RUNS / v, RUNS / runs[k]).items()} for k, v in cbhave.items()}
    out.update(compare({k: per_problem(v) for k, v in have.items()}, seed, contrasts, cb))
    return out


def selftest():
    rng = np.random.default_rng(0)
    pids = [f"p{i}" for i in range(200)]
    def arm(pc, pl):
        return {p: {"correct": float(rng.binomial(4, pc) / 4), "looped": float(rng.binomial(4, pl) / 4), "cut": 0.0} for p in pids}
    P = {"base": arm(0.3, 0.5), "rule4": arm(0.6, 0.1), "rulectl4": arm(0.32, 0.5)}
    cb = {"base": {p: 0.5 for p in pids}, "rule4": {p: 0.7 for p in pids}, "rulectl4": {p: 0.5 for p in pids}}
    r = compare(P, 1, [("rule4", "rulectl4")], cb)
    assert r["arms"]["rule4"]["dacc"][1] > 0 and r["arms"]["rule4"]["dL"][2] < 0, r["arms"]["rule4"]
    assert r["rule4-rulectl4"]["dacc"][1] > 0
    assert r["cb"]["rule4"]["label"] == "beyond forcing" and r["cb"]["rulectl4"]["label"] == "within forcing"
    assert abs(r["arms"]["rule4"]["dacc"][0] - (r["arms"]["rule4"]["acc"] - r["arms"]["base"]["acc"])) < 1e-12
    res = {"e4c": {"4b": {"complete": True, "arms": {"rule4": {"dacc": [0.0, -0.01, 0.01]}}},
                   "9b": {"complete": True, "arms": {"rule4": {"dacc": [-0.03, -0.05, -0.01]}}}},
           "e6": {"complete": True, "arms": {"rule4": {"dacc": [0.1, 0.08, 0.12]}, "rulectl4": {"dacc": [0.06, 0.04, 0.08]}},
                  "rule4-rulectl4": {"dacc": [0.04, 0.01, 0.07]}, "sp4-ctl4": {"dacc": [0.05, -0.01, 0.1]}},
           "e7": {"complete": False}}
    pr, w = predict(res)
    assert pr == {"E4c-P1_4b": "holds", "E4c-P1_9b": "fails", "E6-P1": "holds", "E6-P2": "fails", "E6-P3": "fails",
                  "E7-P1": "untested", "E7-P2": "untested"}, pr
    assert w["E6"] == "matched control heads gain less" and w["E4c"] == "report the cost at the failing size", w
    print("e467 selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/e467_analysis.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    flips = {}
    res = {"e4c": {s: family(r, SEED["e4c"]) for s, r in E4C.items()},
           "e6": family(E6, SEED["e6"], [("rule4", "rulectl4"), ("sp4", "ctl4")], E6CB, "oly"),
           "e7": family(E7, SEED["e7"], [("rule4", "rulectl4"), ("rule4", "sp_p50")], E7CB, "m500", flips)}
    res["predictions"], res["wording"] = predict(res)
    res["grade_flips"] = flips
    res["bootstrap"] = {"B": NB, "seeds": SEED}
    write_json(args.out, res)
    print(json.dumps({"predictions": res["predictions"], "wording": res["wording"]}, indent=1))


if __name__ == "__main__":
    main()
