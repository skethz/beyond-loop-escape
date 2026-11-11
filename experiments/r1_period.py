#!/usr/bin/env python3
"""R1 (the project log R1 + R2 + R7 registration): is truncation period-selective for the rule's heads at 2B, 4B and 9B? CPU.

Per sample: loopdetect.detect over ids before the first </think> (as t98_analyze.load); if a loop is detected at t, its
period p = fp_analyze.period(ids, t). Bins: short p < 256, mid 256 <= p < 1024, long p >= 1024.
Per family and arm: loop counts by bin; r_short = n_short(arm) / n_short(base), r_long likewise; problem bootstrap
(2,000, seed 61) of r_long - r_short (resampling problems, the same draw for arm and base).
Registered prediction R1-P1, per size (2b, 4b, 9b; MATH-500, rule4): r_short <= 0.5 and CI lower of (r_long - r_short)
> 0 -> "period-selective". Replication check: 2B sp4 against the 2B base must give short 338 -> 38 (section 6.1).
  r1_period.py [--out FILE] [--selftest]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, write_json
from fp_analyze import period
from loopdetect import detect, think_end

CLOSE = 248069
SEED, NB = 61, 2000
FAM = {
    "m500_2b": {"base": "s1/m500/q2b_base", "rule4": "x/m500/q2b_alog_rule4", "rulectl4": "x/m500/q2b_alog_rulectl4",
                "sp4": "s3b/m500/q2b_alog_sp4"},
    "m500_4b": {"base": "x/g/q4b_base", "rule4": "x/g/q4b_alog_rule4", "rulectl4": "x/g/q4b_alog_rulectl4"},
    "m500_9b": {"base": "x/g/q9b_base", "rule4": "x/g/q9b_alog_rule4", "rulectl4": "x/g/q9b_alog_rulectl4"},
    "oly_2b": {"base": "s1y/olympiad/q2b", "rule4": "h1/olympiad/q2b_alog_rule4", "sp4": "h1/olympiad/q2b_alog_sp4"},
    "oly_4b": {"base": "s1y/olympiad/q4b", "rule4": "h1/olympiad/q4b_alog_rule4", "rulectl4": "h1/olympiad/q4b_alog_rulectl4"},
    "oly_9b": {"base": "s1y/olympiad/q9b", "rule4": "h1/olympiad/q9b_alog_rule4", "rulectl4": "h1/olympiad/q9b_alog_rulectl4"},
}
PRED = {"2b": "m500_2b", "4b": "m500_4b", "9b": "m500_9b"}


def bin_of(p):
    return "short" if p < 256 else ("long" if p >= 1024 else "mid")


def per_problem(rows):
    """rows: iterable of (problem id, token ids). Returns {pid: {"short": n, "mid": n, "long": n, "n": samples}}."""
    out = {}
    for pid, ids in rows:
        d = out.setdefault(pid, {"short": 0, "mid": 0, "long": 0, "n": 0})
        d["n"] += 1
        t = detect(ids, think_end(ids, CLOSE))
        if t is not None:
            d[bin_of(period(ids, t))] += 1
    return out


def read(rel):
    p = RUN_ROOT / "runs" / rel
    assert json.loads((p / "run.json").read_text()).get("status") == "complete", rel
    for l in (p / "generations.jsonl").read_text().split("\n"):
        if l:
            r = json.loads(l)
            yield r["id"], r["token_ids"]


def compare(base, arm, rng_seed):
    pids = sorted(base)
    assert sorted(arm) == pids
    B = {k: np.array([base[p][k] for p in pids], dtype=float) for k in ("short", "mid", "long")}
    A = {k: np.array([arm[p][k] for p in pids], dtype=float) for k in ("short", "mid", "long")}
    out = {"n_base": {k: int(B[k].sum()) for k in B}, "n_arm": {k: int(A[k].sum()) for k in A}}
    rs, rl = A["short"].sum() / B["short"].sum(), A["long"].sum() / B["long"].sum()
    idx = np.random.default_rng(rng_seed).integers(0, len(pids), size=(NB, len(pids)))
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = A["short"][idx].sum(1) / B["short"][idx].sum(1)
        bl = A["long"][idx].sum(1) / B["long"][idx].sum(1)
    d = bl - bs
    d = d[np.isfinite(d)]
    out.update(r_short=float(rs), r_long=float(rl), diff=[float(rl - rs), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
               n_boot_finite=int(len(d)))
    return out


def selftest():
    cyc = lambda n, p, base: [base + (i % p) for i in range(n)]
    pre = list(range(1000, 1300))
    rows = [("a", pre + cyc(400, 20, 5000)), ("a", pre + cyc(4700, 1500, 7000)), ("b", pre), ("b", pre + cyc(1200, 300, 9000))]
    pp = per_problem(rows)
    assert pp["a"]["short"] == 1 and pp["a"]["long"] == 1 and pp["b"]["mid"] == 1 and pp["b"]["n"] == 2, pp
    print("r1 selftest ok", pp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/r1_period.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    res = {"bins": {"short": "p < 256", "mid": "256 <= p < 1024", "long": "p >= 1024"}, "families": {}}
    for f, runs in FAM.items():
        D = {k: per_problem(read(v)) for k, v in runs.items()}
        res["families"][f] = {k: compare(D["base"], D[k], SEED) for k in runs if k != "base"}
        res["families"][f]["base_counts"] = {b: int(sum(d[b] for d in D["base"].values())) for b in ("short", "mid", "long")}
        print(f, json.dumps(res["families"][f]), flush=True)
    sp = res["families"]["m500_2b"]["sp4"]
    res["replication_sp4"] = {"short_base": sp["n_base"]["short"], "short_sp4": sp["n_arm"]["short"],
                              "matches_338_38": sp["n_base"]["short"] == 338 and sp["n_arm"]["short"] == 38}
    pred = {}
    for s, f in PRED.items():
        v = res["families"][f]["rule4"]
        pred[s] = "period-selective" if (v["r_short"] <= 0.5 and v["diff"][1] > 0) else "not period-selective"
    res["R1-P1"] = {"per_size": pred, "holds_all": all(x == "period-selective" for x in pred.values())}
    write_json(args.out, res)
    print(json.dumps({"replication": res["replication_sp4"], "R1-P1": res["R1-P1"]}, indent=1))


if __name__ == "__main__":
    main()
