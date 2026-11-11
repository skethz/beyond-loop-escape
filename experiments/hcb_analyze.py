#!/usr/bin/env python3
"""HCB (the project log HCB registration, 2026-11-10): do the held-out OlympiadBench edits survive forced termination?
The paper's test (i), compare every edit with cap-and-box forcing (CB), applied to the held-out H1 arms.

CB runs: cb3.py (S1y, unchanged) on each H1/T97 plain run -> runs/hcb/olympiadcb/<arm dir>.
Base CB: S1y's runs/s1y/olympiadcb/<size> (cb3.py on runs/s1y/olympiad/<size>, the H1 bases).
Per arm: d_cb = mean over problems of (arm CB accuracy - base CB accuracy), 4 samples per problem averaged first;
problem bootstrap 2,000, seed 47, 95% percentile CI. Contrasts are paired by problem the same way.
Registered predictions (fixed before any HCB output):
  HCB-P1  d_cb(R3) CI upper < 0                     (escape is below the base under forcing, held-out)
  HCB-P2  d_cb(sp4) - d_cb(R3) CI lower > 0          (prevention vs escape separate under forcing)
  HCB-P3  d_cb(rule4 2B) - d_cb(R3) CI lower > 0     (the base-only rule separates from escape too)
Registered question (no direction): each prevention arm is "beyond forcing" (CI lower > 0), "below forcing"
(CI upper < 0) or "within forcing"; at 4B/9B, rule4 vs rulectl4 under CB is "specific under forcing" if the
difference's CI lower > 0, else "not specific under forcing".
Descriptive: plain d (recomputed; must equal H1's), base CB gain C = base CB - base plain, recovery = d_plain / C.
Checks: every CB file has 2,696 rows over 674 problems x 4 samples; the CB file's stage-0 (plain) grade equals the
source plain run's `correct` except for at most MAX_MISMATCH samples (grader verdict flips; listed in the output).
Plain columns use cb3's stage-0 re-grade, so d_plain can differ from H1's by such flips. Unfinished runs -> "untested".
  hcb_analyze.py [--out PATH] [--arm-root DIR]   (--arm-root: smoke only, e.g. point every arm at the base CB)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, write_json

RUNS = RUN_ROOT / "runs"
ARMS = {  # name: (size, plain source run relative to runs/)
    "R3": ("q2b", "t97/olympiad/q2b_col_r3_s-24"),
    "sp4": ("q2b", "h1/olympiad/q2b_alog_sp4"),
    "rule4_2b": ("q2b", "h1/olympiad/q2b_alog_rule4"),
    "rule4_4b": ("q4b", "h1/olympiad/q4b_alog_rule4"),
    "rulectl4_4b": ("q4b", "h1/olympiad/q4b_alog_rulectl4"),
    "rule4_9b": ("q9b", "h1/olympiad/q9b_alog_rule4"),
    "rulectl4_9b": ("q9b", "h1/olympiad/q9b_alog_rulectl4"),
}
PREVENTION = ["sp4", "rule4_2b", "rule4_4b", "rule4_9b", "rulectl4_4b", "rulectl4_9b"]
B, SEED = 2000, 47
# The grader can return different verdicts for the same prediction string across runs (seen before any HCB output:
# S1y base 4B olympiad_2423 x4 and 9B olympiad_2303 x2 graded False in the plain run and True by cb3's re-grade).
# Both CB columns come from cb3's own re-grade, so arm and base are graded by the same pipeline. A run with more than
# MAX_MISMATCH such samples (0.4%) is an instrumentation failure.
MAX_MISMATCH = 10
MISMATCH = {}


def rows(p):
    return [json.loads(l) for l in Path(p).read_text().split("\n") if l]


def complete(d):
    try:
        return json.loads((Path(d) / "run.json").read_text()).get("status") == "complete"
    except FileNotFoundError:
        return False


def load_cb(cb_dir, plain_dir):
    cb, plain = rows(Path(cb_dir) / "generations.jsonl"), rows(Path(plain_dir) / "generations.jsonl")
    pc = {(r["id"], r["sample"]): bool(r["correct"]) for r in plain}
    assert len(cb) == 2696 and len({r["id"] for r in cb}) == 674, (cb_dir, len(cb))
    mism = sorted(f"{r['id']}#{r['sample']}" for r in cb if pc[(r["id"], r["sample"])] != bool(r["stage_correct"][0]))
    MISMATCH[str(cb_dir)] = mism
    assert len(mism) <= MAX_MISMATCH, (cb_dir, "stage-0 grade differs from the plain run", len(mism))
    out = {}
    for r in cb:
        out.setdefault(r["id"], [[], []])
        out[r["id"]][0].append(float(r["stage_correct"][0]))
        out[r["id"]][1].append(float(r["correct"]))
    return {k: (np.mean(v[0]), np.mean(v[1])) for k, v in out.items()}


def ci(vec_by_pid, pids, rng_idx):
    v = np.array([vec_by_pid[p] for p in pids])
    bs = v[rng_idx].mean(axis=1)
    return [round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/hcb_analysis.json")
    ap.add_argument("--arm-root", type=Path, default=RUNS / "hcb/olympiadcb")
    args = ap.parse_args()
    base = {s: load_cb(RUNS / f"s1y/olympiadcb/{s}", RUNS / f"s1y/olympiad/{s}") for s in ("q2b", "q4b", "q9b")}
    pids = sorted(base["q2b"])
    assert all(sorted(base[s]) == pids for s in base)
    idx = np.random.default_rng(SEED).integers(0, len(pids), size=(B, len(pids)))
    res, unfinished, d_plain, d_cb = {"base": {}}, [], {}, {}
    for s, b in base.items():
        pl, cb = np.mean([b[p][0] for p in pids]), np.mean([b[p][1] for p in pids])
        res["base"][s] = {"plain": round(float(pl), 4), "cb": round(float(cb), 4), "C": round(float(cb - pl), 4)}
    for name, (s, src) in ARMS.items():
        cbd = args.arm_root / Path(src).name
        if not complete(cbd):
            unfinished.append(name)
            continue
        a = load_cb(cbd, RUNS / src)
        d_plain[name] = {p: a[p][0] - base[s][p][0] for p in pids}
        d_cb[name] = {p: a[p][1] - base[s][p][1] for p in pids}
        C = res["base"][s]["C"]
        dp = ci(d_plain[name], pids, idx)
        res[name] = {"size": s, "plain": round(float(np.mean([a[p][0] for p in pids])), 4),
                     "cb": round(float(np.mean([a[p][1] for p in pids])), 4), "d_plain": dp,
                     "d_cb": ci(d_cb[name], pids, idx), "recovery": round(dp[0] / C, 3) if C else None}

    def contrast(x, y):
        if x in d_cb and y in d_cb:
            return ci({p: d_cb[x][p] - d_cb[y][p] for p in pids}, pids, idx)
        return None

    res["contrasts_cb"] = {"sp4-R3": contrast("sp4", "R3"), "rule4_2b-R3": contrast("rule4_2b", "R3"),
                           "rule4_4b-rulectl4_4b": contrast("rule4_4b", "rulectl4_4b"),
                           "rule4_9b-rulectl4_9b": contrast("rule4_9b", "rulectl4_9b")}
    c = res["contrasts_cb"]
    pred = {
        "HCB-P1": "untested" if "R3" not in res else ("holds" if res["R3"]["d_cb"][2] < 0 else "fails"),
        "HCB-P2": "untested" if c["sp4-R3"] is None else ("holds" if c["sp4-R3"][1] > 0 else "fails"),
        "HCB-P3": "untested" if c["rule4_2b-R3"] is None else ("holds" if c["rule4_2b-R3"][1] > 0 else "fails"),
    }
    labels = {}
    for name in PREVENTION:
        if name in res:
            lo, hi = res[name]["d_cb"][1:]
            labels[name] = "beyond forcing" if lo > 0 else ("below forcing" if hi < 0 else "within forcing")
    for k in ("rule4_4b-rulectl4_4b", "rule4_9b-rulectl4_9b"):
        if c[k] is not None:
            labels[k] = "specific under forcing" if c[k][1] > 0 else "not specific under forcing"
    res.update(predictions=pred, labels=labels, unfinished=unfinished, bootstrap={"B": B, "seed": SEED},
               arm_root=str(args.arm_root), grade_mismatch=MISMATCH)
    write_json(args.out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
