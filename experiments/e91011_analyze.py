#!/usr/bin/env python3
"""E9 + E10 + E11 (the project log "E9 + E10 + E11 registration", written before any E9/E10/E11 generation). CPU.

Per run (t98_analyze.load): per sample looped (loopdetect over thinking), correct, cut; per problem the mean over its
samples (n = 1 for greedy x_gen.py runs, 4 for math500.py / mathset.py). Paired changes from the base are problem-level;
problem bootstrap 2,000 with one index matrix per family (seeds E9 71, E10 72, E11 73). Values are fractions.
share_L(x) = mean dL(x) / mean dL(rule4) over the same problems (bootstrap: ratio of the resampled means, same index
matrix); share_acc likewise with dacc.

E9   4B greedy MATH-500 (x_gen.py, 500 problems): base x/g/q4b_base, rule4 x/g/q4b_alog_rule4 (L17H6, L21H7, L4H9,
     L2H23); arms e9/g/q4b_alog_s_<head> (one head), e9/g/q4b_alog_early2 (L2H23, L4H9), e9/g/q4b_alog_late2 (L17H6,
     L21H7). All A_log += ln 4096.
     Revision 1 (scripts/e91011_analyze_v1.py, md5 b6737e00; withdrawn before any E9/E10/E11 output was read, the project log
     "E9/E10 decision rule, revision 2"): E9-P1 share_L(s_L17H6) >= 0.5; E9-P2 L17H6 has the most negative point dL of
     the singles; E9-P3 share_L(late2) >= 0.75 and share_L(early2) <= 0.25. Those cutoffs were chosen by root.
     Revision 2 (E9 and E10; same scheme as E12 revision 2): each share_L of the rule's loop reduction is placed by its
     95% CI against 0 and 1 (category(): reverse / exceeds / full / part / wide / none) with a fixed sentence per
     category (CAT_TEXT) that prints the CI; Bonferroni robustness over the family's primary calls is flagged.
     E9 primary calls (k = 9): share_L of the four singles, early2 and late2; and dL(s_L17H6) - dL(other single) for
     the three other singles (paired CI; "L17H6 reduces loops more than every other single head" only if all three CI
     uppers are < 0). Descriptive: the sum of the four single shares and early2 + late2 against 1.
E10  0.8B and 2B frozen MATH-500 (math500.py, 500 x 4): the rule's heads split by zero-input horizon (e91011_build.py).
     0.8B base m500/original, rule4 e7/m500/q08_alog_rule4, long2 (L12H12, L4H11), short2 (L13H13, L14H6).
     2B base s1/m500/q2b_base, rule4 x/m500/q2b_alog_rule4, long2 (L14H9, L12H12), short2 (L17H8, L17H13).
     Revision 1 (withdrawn as above): E10-P1 share_L(long2) >= 0.75 and dL(long2) CI upper < 0; E10-P2 share_L(short2)
     <= 0.25.
     Revision 2 primary calls (k = 4): share_L(long2) and share_L(short2) at 0.8B and 2B, categories as in E9.
     Composite, fixed: if long2 is "full" and short2 is "none" or "reverse" at both sizes -> "At both 0.8B and 2B the
     rule's loop reduction is not distinguishable from that of its two long-horizon heads alone, and its two
     short-horizon heads add no detectable part." No composite otherwise. Descriptive: long2 + short2 against 1.
     A share is "undefined" if dL(rule4) has a CI that includes 0.
E11  0.8B held-out OlympiadBench (mathset.py --data olympiad, 674 x 4; CB cb3.py): base s1y/olympiad/q08 (CB
     s1y/olympiadcb/q08); arms e11/olympiad/{q08_alog_rule4, q08_alog_rulectl4, sp_p50} (CB e11/olympiadcb/...).
     E11-P1  dacc(rule4) CI lower > 0.     E11-P2  dacc(rule4) - dacc(rulectl4) CI lower > 0.
     E11-P3  d_cb(rule4) CI lower > 0 (beyond forcing).
     Wording: P1 and P2 -> "on held-out OlympiadBench the rule also helps the original 0.8B model, and its controls do
     not" (+ P3: "and it stays ahead under forced termination"); P1 fails -> "at 0.8B the rule's gain does not carry to
     held-out OlympiadBench".
Descriptive: every arm's L, acc, cut, dL, dacc, dcut; share_acc; E9 sum of single-head shares; E11 rule4 - sp_p50.
A prediction is "untested" while any run it needs is incomplete.
  e91011_analyze.py [--out FILE] [--selftest]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json

RUNS = RUN_ROOT / "runs"
NB = 2000
SEED = {"e9": 71, "e10": 72, "e11": 73}
SINGLES = ["s_L17H6", "s_L21H7", "s_L4H9", "s_L2H23"]
E9 = {"base": "x/g/q4b_base", "rule4": "x/g/q4b_alog_rule4",
      **{s: f"e9/g/q4b_alog_{s}" for s in SINGLES}, "early2": "e9/g/q4b_alog_early2", "late2": "e9/g/q4b_alog_late2"}
E10 = {"0.8b": {"base": "m500/original", "rule4": "e7/m500/q08_alog_rule4",
                "long2": "e10/m500/q08_alog_rule_long2", "short2": "e10/m500/q08_alog_rule_short2"},
       "2b": {"base": "s1/m500/q2b_base", "rule4": "x/m500/q2b_alog_rule4",
              "long2": "e10/m500/q2b_alog_rule_long2", "short2": "e10/m500/q2b_alog_rule_short2"}}
E11 = {"base": "s1y/olympiad/q08", "rule4": "e11/olympiad/q08_alog_rule4", "rulectl4": "e11/olympiad/q08_alog_rulectl4",
       "sp_p50": "e11/olympiad/sp_p50"}
E11CB = {"base": "s1y/olympiadcb/q08", "rule4": "e11/olympiadcb/q08_alog_rule4",
         "rulectl4": "e11/olympiadcb/q08_alog_rulectl4", "sp_p50": "e11/olympiadcb/sp_p50"}
F = ("looped", "correct", "cut")


def done(rel):
    p = RUNS / rel / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "complete"


def per_problem(rel, n):
    from t98_analyze import load
    R = load("runs/" + rel)
    assert all(sorted(v) == list(range(n)) for v in R.values()), (rel, n)
    return {p: {f: float(np.mean([R[p][s][f] for s in range(n)])) for f in F} for p in R}


K = {"e9": 9, "e10": 4}


def ci(v, idx, alpha=0.05):
    m = v[idx].mean(1)
    return [float(v.mean()), float(np.percentile(m, 50 * alpha)), float(np.percentile(m, 100 - 50 * alpha))]


def ratio(a, b, idx, alpha=0.05):
    """mean(a) / mean(b) with the bootstrap of the ratio of resampled means."""
    r = a[idx].mean(1) / b[idx].mean(1)
    return [float(a.mean() / b.mean()), float(np.percentile(r, 50 * alpha)), float(np.percentile(r, 100 - 50 * alpha))]


def category(c):
    lo, hi = c[1], c[2]
    if hi < 0:
        return "reverse"
    if lo > 1:
        return "exceeds"
    if lo > 0:
        return "full" if hi >= 1 else "part"
    return "wide" if hi >= 1 else "none"


def compare(P, seed, share_ref=None, contrasts=(), cb=None, k_bonf=None, share_sums=None):
    pids = sorted(P["base"])
    for k in P:
        assert sorted(P[k]) == pids, k
    idx = np.random.default_rng(seed).integers(0, len(pids), size=(NB, len(pids)))
    A = {k: {f: np.array([P[k][p][f] for p in pids]) for f in F} for k in P}
    out = {"n_problems": len(pids), "arms": {}}
    for k in P:
        out["arms"][k] = {n: float(A[k][f].mean()) for f, n in zip(F, ("L", "acc", "cut"))}
        if k == "base":
            continue
        for f, n in zip(F, ("dL", "dacc", "dcut")):
            out["arms"][k][n] = ci(A[k][f] - A["base"][f], idx)
    ab = 0.05 / k_bonf if k_bonf else None
    if share_ref in A:
        dref = {f: A[share_ref][f] - A["base"][f] for f in ("looped", "correct")}
        for k in A:
            if k not in ("base", share_ref):
                out["arms"][k]["share_L"] = ratio(A[k]["looped"] - A["base"]["looped"], dref["looped"], idx)
                out["arms"][k]["share_acc"] = ratio(A[k]["correct"] - A["base"]["correct"], dref["correct"], idx)
                if ab:
                    out["arms"][k]["share_L_bonf"] = ratio(A[k]["looped"] - A["base"]["looped"], dref["looped"], idx, ab)
        for name, arms in (share_sums or {}).items():
            if all(a in A for a in arms):
                out.setdefault("share_sum_L", {})[name] = ratio(sum(A[a]["looped"] - A["base"]["looped"] for a in arms),
                                                               dref["looped"], idx)
    for a, b in contrasts:
        if a in A and b in A:
            out[f"{a}-{b}"] = {"dacc": ci(A[a]["correct"] - A[b]["correct"], idx),
                               "dL": ci(A[a]["looped"] - A[b]["looped"], idx)}
            if ab:
                out[f"{a}-{b}"]["dL_bonf"] = ci(A[a]["looped"] - A[b]["looped"], idx, ab)
    if cb is not None and "base" in cb:
        out["cb"] = {}
        for k in cb:
            assert sorted(cb[k]) == pids, ("cb", k)
            v = np.array([cb[k][p] for p in pids])
            out["cb"][k] = {"acc": float(v.mean())}
            if k != "base":
                c = ci(v - np.array([cb["base"][p] for p in pids]), idx)
                out["cb"][k].update(d_cb=c, label="beyond forcing" if c[1] > 0 else "below forcing" if c[2] < 0 else "within forcing")
    return out


def family(runs, n, seed, share_ref=None, contrasts=(), cbruns=None, k_bonf=None, share_sums=None):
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
            from hcb_analyze import load_cb
            cb = {k: {p: x[1] for p, x in load_cb(RUNS / v, RUNS / runs[k]).items()} for k, v in cbhave.items()}
    out.update(compare({k: per_problem(v, n) for k, v in have.items()}, seed, share_ref, contrasts, cb, k_bonf, share_sums))
    return out


CAT_TEXT = {"full": "{s} is not distinguishable from all of the rule's loop reduction ({v}).",
            "part": "{s} accounts for part of the rule's loop reduction ({v}).",
            "none": "{s} accounts for no detectable part of the rule's loop reduction ({v}).",
            "wide": "{s} has an unresolved share of the rule's loop reduction: its CI spans both 0 and 1 ({v}).",
            "reverse": "{s} works against the rule's loop reduction ({v}).",
            "exceeds": "{s} exceeds the rule's loop reduction ({v})."}
BONF_FLAG = " This does not survive Bonferroni correction for the family's {k} primary calls ({b})."
E9_SUBJ = {"s_L17H6": "At 4B, head L17H6 alone", "s_L21H7": "At 4B, head L21H7 alone", "s_L4H9": "At 4B, head L4H9 alone",
           "s_L2H23": "At 4B, head L2H23 alone", "early2": "At 4B, the two early-layer heads (L2H23, L4H9)",
           "late2": "At 4B, the two late-layer heads (L17H6, L21H7)"}
E10_SUBJ = {"long2": "At {s}, the rule's two long-horizon heads", "short2": "At {s}, the rule's two short-horizon heads"}
E10_COMPOSITE = ("At both 0.8B and 2B the rule's loop reduction is not distinguishable from that of its two long-horizon "
                 "heads alone, and its two short-horizon heads add no detectable part.")
fmt_share = lambda c: f"share {c[0]:.2f}, 95% CI [{c[1]:.2f}, {c[2]:.2f}]"


def share_call(fam, arm, subj, k, pr, w, key):
    """Revision 2 call for one share of the rule's loop reduction."""
    if fam["arms"]["rule4"]["dL"][1] <= 0 <= fam["arms"]["rule4"]["dL"][2]:
        pr[key] = "undefined"
        return
    c, cb = fam["arms"][arm]["share_L"], fam["arms"][arm]["share_L_bonf"]
    pr[key] = category(c)
    w[key] = CAT_TEXT[pr[key]].format(s=subj, v=fmt_share(c))
    if category(cb) != pr[key]:
        pr[key + "_bonf"] = category(cb)
        w[key] += BONF_FLAG.format(k=k, b=f"{100 * (1 - 0.05 / k):.2f}% CI [{cb[1]:.2f}, {cb[2]:.2f}]")


def predict(res):
    """Revision 2 for E9 and E10 (categories against 0 and 1); E11 unchanged (CI against 0, registered)."""
    pr, w = {}, {}
    e9 = res["e9"]
    if e9.get("complete"):
        for arm, subj in E9_SUBJ.items():
            share_call(e9, arm, subj, K["e9"], pr, w, f"E9_{arm}")
        others = [s for s in SINGLES if s != "s_L17H6"]
        diffs = {o: e9[f"s_L17H6-{o}"]["dL"] for o in others}
        bonf = {o: e9[f"s_L17H6-{o}"]["dL_bonf"] for o in others}
        more = all(d[2] < 0 for d in diffs.values())
        pr["E9_L17H6_vs_singles"] = "more" if more else "not separated"
        txt = "; ".join(f"vs {o[2:]} {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" for o, d in diffs.items())
        w["E9_L17H6_vs_singles"] = ((f"At 4B, head L17H6 alone reduces loops more than each other single rule head "
                                     f"(paired dL differences {txt}).") if more else
                                    f"At 4B, head L17H6 is not separated from every other single rule head ({txt}).")
        if more != all(d[2] < 0 for d in bonf.values()):
            pr["E9_L17H6_vs_singles_bonf"] = "not separated" if more else "more"
            w["E9_L17H6_vs_singles"] += BONF_FLAG.format(k=K["e9"], b="; ".join(
                f"vs {o[2:]} [{d[1]:+.3f}, {d[2]:+.3f}]" for o, d in bonf.items()))
    else:
        pr.update({f"E9_{a}": "untested" for a in E9_SUBJ})
        pr["E9_L17H6_vs_singles"] = "untested"
    for s in ("0.8b", "2b"):
        f = res["e10"][s]
        for arm in ("long2", "short2"):
            if f.get("complete"):
                share_call(f, arm, E10_SUBJ[arm].format(s=s.upper()), K["e10"], pr, w, f"E10_{s}_{arm}")
            else:
                pr[f"E10_{s}_{arm}"] = "untested"
    if all(pr[f"E10_{s}_{a}"] not in ("untested", "undefined") for s in ("0.8b", "2b") for a in ("long2", "short2")):
        hold = all(pr[f"E10_{s}_long2"] == "full" and pr[f"E10_{s}_short2"] in ("none", "reverse") for s in ("0.8b", "2b"))
        pr["E10_composite"] = "holds" if hold else "fails"
        if hold:
            w["E10_composite"] = E10_COMPOSITE
    else:
        pr["E10_composite"] = "untested"
    desc = {}
    for fam, f in (("e9", res["e9"]), ("e10_0.8b", res["e10"]["0.8b"]), ("e10_2b", res["e10"]["2b"])):
        for name, c in f.get("share_sum_L", {}).items():
            rel = "more than" if c[1] > 1 else ("less than" if c[2] < 1 else "not distinguishable from")
            desc[f"{fam}_{name}"] = (f"{fam} {name}: the separate shares of the rule's loop reduction sum to {c[0]:.2f} "
                                     f"(95% CI [{c[1]:.2f}, {c[2]:.2f}]), {rel} the rule's.")
    w["descriptive"] = desc
    e11 = res["e11"]
    if e11.get("complete"):
        pr["E11-P1"] = "holds" if e11["arms"]["rule4"]["dacc"][1] > 0 else "fails"
        pr["E11-P2"] = "holds" if e11["rule4-rulectl4"]["dacc"][1] > 0 else "fails"
        pr["E11-P3"] = "holds" if e11["cb"]["rule4"]["d_cb"][1] > 0 else "fails"
        if pr["E11-P1"] == "fails":
            w["E11"] = "at 0.8B the rule's gain does not carry to held-out OlympiadBench"
        elif pr["E11-P2"] == "holds":
            w["E11"] = ("on held-out OlympiadBench the rule also helps the original 0.8B model, and its controls do not"
                        + (", and it stays ahead under forced termination" if pr["E11-P3"] == "holds" else ""))
        else:
            w["E11"] = "report: rule4 gains on held-out OlympiadBench at 0.8B but is not separated from its controls"
    else:
        pr.update({"E11-P1": "untested", "E11-P2": "untested", "E11-P3": "untested"})
    return pr, w


def selftest():
    rng = np.random.default_rng(0)
    pids = [f"p{i}" for i in range(300)]

    def arm(pl, pc, n=4):
        return {p: {"looped": float(rng.binomial(n, pl) / n), "correct": float(rng.binomial(n, pc) / n), "cut": 0.0} for p in pids}
    P = {"base": arm(0.6, 0.3), "rule4": arm(0.2, 0.6), "long2": arm(0.26, 0.55), "short2": arm(0.57, 0.32)}
    r = compare(P, 1, "rule4")
    a = r["arms"]
    assert 0.75 < a["long2"]["share_L"][0] < 0.95 and a["short2"]["share_L"][0] < 0.2, (a["long2"]["share_L"], a["short2"]["share_L"])
    assert a["long2"]["share_L"][1] <= a["long2"]["share_L"][0] <= a["long2"]["share_L"][2]
    d = np.array([P["long2"][p]["looped"] - P["base"][p]["looped"] for p in sorted(pids)])
    dr = np.array([P["rule4"][p]["looped"] - P["base"][p]["looped"] for p in sorted(pids)])
    assert abs(a["long2"]["share_L"][0] - d.mean() / dr.mean()) < 1e-12
    # Revision 2: deterministic copies give exact shares 1 (copy of rule4) and 0 (copy of the base).
    base, rule = P["base"], P["rule4"]
    e9P = {"base": base, "rule4": rule, "s_L17H6": dict(rule), "s_L21H7": dict(base), "s_L4H9": dict(base),
           "s_L2H23": dict(base), "early2": dict(base), "late2": dict(rule)}
    e9 = compare(e9P, 2, "rule4", [("s_L17H6", o) for o in SINGLES if o != "s_L17H6"], None, K["e9"],
                 {"singles": SINGLES, "early2+late2": ["early2", "late2"]})
    e9["complete"] = True
    e10P = {"base": base, "rule4": rule, "long2": dict(rule), "short2": dict(base)}
    e10 = compare(e10P, 3, "rule4", (), None, K["e10"], {"long2+short2": ["long2", "short2"]})
    e10["complete"] = True
    pr, w = predict({"e9": e9, "e10": {"0.8b": e10, "2b": e10}, "e11": {"complete": False}})
    want = {"E9_s_L17H6": "full", "E9_s_L21H7": "none", "E9_s_L4H9": "none", "E9_s_L2H23": "none", "E9_early2": "none",
            "E9_late2": "full", "E9_L17H6_vs_singles": "more", "E10_0.8b_long2": "full", "E10_0.8b_short2": "none",
            "E10_2b_long2": "full", "E10_2b_short2": "none", "E10_composite": "holds", "E11-P1": "untested",
            "E11-P2": "untested", "E11-P3": "untested"}
    assert pr == want, pr
    assert w["E10_composite"] == E10_COMPOSITE and "share 1.00, 95% CI [1.00, 1.00]" in w["E9_s_L17H6"], w
    assert abs(e9["share_sum_L"]["singles"][0] - 1.0) < 1e-12 and abs(e9["share_sum_L"]["early2+late2"][0] - 1.0) < 1e-12
    b = e9["s_L17H6-s_L21H7"]
    assert b["dL_bonf"][1] <= b["dL"][1] <= b["dL"][2] <= b["dL_bonf"][2]
    for c, k in (([0, -0.3, -0.1], "reverse"), ([0, 1.1, 1.4], "exceeds"), ([0, 0.2, 1.3], "full"),
                 ([0, 0.2, 0.8], "part"), ([0, -0.2, 1.2], "wide"), ([0, -0.2, 0.6], "none")):
        assert category(c) == k, (c, k)
    und = compare({"base": base, "rule4": dict(base), "long2": rule, "short2": dict(base)}, 4, "rule4", (), None,
                  K["e10"])
    und["complete"] = True
    pr2, _ = predict({"e9": {"complete": False}, "e10": {"0.8b": und, "2b": und}, "e11": {"complete": False}})
    assert pr2["E10_0.8b_long2"] == "undefined" and pr2["E10_composite"] == "untested", pr2
    print("e91011 selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/e91011_analysis.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    res = {"e9": family(E9, 1, SEED["e9"], "rule4", [("s_L17H6", o) for o in SINGLES if o != "s_L17H6"], None, K["e9"],
                        {"singles": SINGLES, "early2+late2": ["early2", "late2"]}),
           "e10": {s: family(r, 4, SEED["e10"], "rule4", (), None, K["e10"], {"long2+short2": ["long2", "short2"]})
                   for s, r in E10.items()},
           "e11": family(E11, 4, SEED["e11"], None, [("rule4", "rulectl4"), ("rule4", "sp_p50")], E11CB)}
    if res["e9"].get("arms"):
        a = res["e9"]["arms"]
        if all(s in a for s in SINGLES):
            res["e9"]["sum_single_share_L"] = float(sum(a[s]["share_L"][0] for s in SINGLES))
    res["predictions"], res["wording"] = predict(res)
    res["bootstrap"] = {"B": NB, "seeds": SEED}
    write_json(require_output(args.out), res)
    print(json.dumps({"predictions": res["predictions"], "wording": res["wording"]}, indent=1))


if __name__ == "__main__":
    main()
