#!/usr/bin/env python3
"""E3 (the project log E3 registration): how specific is the base-only rule's head choice? Plus E2b, the rule's 2B MATH-500
residual over cap-and-box forcing. CPU.

E3 per size (2B frozen protocol vs s1 base; 4B and 9B greedy vs x/g bases): 19 same-layer random head sets
(runs/e3/<size>/rand_kk) and the four longest-horizon heads (runs/e3/<size>/long4), all A_log += ln 4096, with the
existing X arms rule4 and rulectl4. Paired changes from the base with x_analyze.family (loop share via loopdetect over
thinking; accuracy; problem bootstrap 2,000, seed 53).
Registered predictions (per size; "untested" unless all 19 random arms are complete):
  E3-P1  dacc(rule4) > max over the 19 random sets of dacc   (rank 1 of 20; p = 0.05 under exchangeability)
  E3-P2  dL(rule4)   < min over the 19 random sets of dL
  E3-L   "selection specific" (P1 and P2), "loop-specific only" (P2, not P1), "accuracy-specific only" (P1, not P2),
         "not specific" (neither).
Registered question: long4 is "beneficial" (dacc CI lower > 0), "harmful" (CI upper < 0) or "null".
Descriptive: random dacc / dL mean, SD, min, max; rule4's and rulectl4's ranks; share of random sets with
dacc >= 0.5 * dacc(rule4) (the abstract's "at most half").
E2b: cb2.py on x/m500/q2b_alog_rule4 and q2b_alog_rulectl4 (runs/e3cb/m500cb/...) vs s1/m500cb/q2b_base, with sp4's
existing s3b CB for reference. d_cb paired by problem (4 samples averaged), bootstrap 2,000, seed 53. Label each:
"beyond forcing" (CI lower > 0), "below forcing" (CI upper < 0), "within forcing". Grade check as hcb_analyze.py:
stage-0 re-grade vs the plain run's `correct`, at most 10 flips per run.
  e3_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, write_json
from x_analyze import family, done

K = 19
SIZES = {"2b": ("s1/m500/q2b_base", "x/m500/q2b_alog_rule4", "x/m500/q2b_alog_rulectl4"),
         "4b": ("x/g/q4b_base", "x/g/q4b_alog_rule4", "x/g/q4b_alog_rulectl4"),
         "9b": ("x/g/q9b_base", "x/g/q9b_alog_rule4", "x/g/q9b_alog_rulectl4")}
CB = {"base": ("s1/m500cb/q2b_base", "s1/m500/q2b_base"),
      "rule4": ("e3cb/m500cb/q2b_alog_rule4", "x/m500/q2b_alog_rule4"),
      "rulectl4": ("e3cb/m500cb/q2b_alog_rulectl4", "x/m500/q2b_alog_rulectl4"),
      "sp4": ("s3b/m500cb/q2b_alog_sp4", "s3b/m500/q2b_alog_sp4")}
SEED, NB, MAX_FLIP = 53, 2000, 10
RUNS = RUN_ROOT / "runs"


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().split("\n") if l]


def cb_table(cbrel, plainrel, flips):
    cb, plain = rows(RUNS / cbrel / "generations.jsonl"), rows(RUNS / plainrel / "generations.jsonl")
    pc = {(r["id"], int(r["sample"])): bool(r["correct"]) for r in plain}
    bad = sorted(f"{r['id']}#{r['sample']}" for r in cb if pc[(r["id"], int(r["sample"]))] != bool(r["stage_correct"][0]))
    flips[cbrel] = bad
    assert len(bad) <= MAX_FLIP, (cbrel, len(bad))
    by = {}
    for r in cb:
        by.setdefault(r["id"], []).append(float(r["correct"]))
    return {k: float(np.mean(v)) for k, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/e3_analysis.json")
    args = ap.parse_args()
    res, unf = {"e3": {}, "e2b": {}}, []
    for size, (base, rule, ctl) in SIZES.items():
        runs = {"base": base, "rule4": rule, "rulectl4": ctl, "long4": f"e3/{size}/long4",
                **{f"rand{k:02d}": f"e3/{size}/rand{k:02d}" for k in range(K)}}
        fam = family(runs, np.random.default_rng(SEED), unf)
        rand = [fam[f"rand{k:02d}"] for k in range(K) if f"rand{k:02d}" in fam]
        out = {"arms": fam, "n_random_complete": len(rand)}
        if rand and "rule4" in fam:
            da = np.array([r["dacc"][0] for r in rand])
            dl = np.array([r["dL"][0] for r in rand])
            r4a, r4l = fam["rule4"]["dacc"][0], fam["rule4"]["dL"][0]
            out["random"] = {"dacc": {"mean": float(da.mean()), "sd": float(da.std(ddof=1)) if len(da) > 1 else None,
                                      "min": float(da.min()), "max": float(da.max())},
                             "dL": {"mean": float(dl.mean()), "sd": float(dl.std(ddof=1)) if len(dl) > 1 else None,
                                    "min": float(dl.min()), "max": float(dl.max())},
                             "rule4_rank_dacc": int(1 + (da >= r4a).sum()), "rule4_rank_dL": int(1 + (dl <= r4l).sum()),
                             "share_dacc_ge_half_rule4": float((da >= 0.5 * r4a).mean())}
            if "rulectl4" in fam:
                out["random"]["rulectl4_rank_dacc"] = int(1 + (da >= fam["rulectl4"]["dacc"][0]).sum())
            if len(rand) == K:
                p1, p2 = bool(r4a > da.max()), bool(r4l < dl.min())
                out["predictions"] = {"E3-P1": "holds" if p1 else "fails", "E3-P2": "holds" if p2 else "fails",
                                      "E3-L": {(True, True): "selection specific", (False, True): "loop-specific only",
                                               (True, False): "accuracy-specific only",
                                               (False, False): "not specific"}[(p1, p2)]}
        if "predictions" not in out:
            out["predictions"] = {"E3-P1": "untested", "E3-P2": "untested", "E3-L": "untested"}
        if "long4" in fam:
            lo, hi = fam["long4"]["dacc"][1:]
            out["long4_label"] = "beneficial" if lo > 0 else ("harmful" if hi < 0 else "null")
        res["e3"][size] = out
    flips, have = {}, {}
    for k, (cbrel, plainrel) in CB.items():
        if done(cbrel):
            have[k] = cb_table(cbrel, plainrel, flips)
        else:
            unf.append(cbrel)
    if "base" in have:
        pids = sorted(have["base"])
        idx = np.random.default_rng(SEED).integers(0, len(pids), size=(NB, len(pids)))
        for k, t in have.items():
            res["e2b"][k] = {"cb_acc": float(np.mean([t[p] for p in pids]))}
            if k == "base":
                continue
            assert sorted(t) == pids, k
            d = np.array([t[p] - have["base"][p] for p in pids])
            ci = [float(d.mean()), float(np.percentile(d[idx].mean(axis=1), 2.5)), float(np.percentile(d[idx].mean(axis=1), 97.5))]
            res["e2b"][k].update(d_cb=ci, label="beyond forcing" if ci[1] > 0 else ("below forcing" if ci[2] < 0 else "within forcing"))
    res.update(unfinished=unf, grade_flips=flips, bootstrap={"B": NB, "seed": SEED})
    write_json(args.out, res)
    print(json.dumps({s: {"pred": v["predictions"], "n": v["n_random_complete"], "random": v.get("random"),
                          "long4": v.get("long4_label")} for s, v in res["e3"].items()}, indent=1))
    print(json.dumps(res["e2b"], indent=1))


if __name__ == "__main__":
    main()
