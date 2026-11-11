#!/usr/bin/env python3
"""FP (the project log FP registration): does loop support need the sp heads' memory to span the loop's repetition period?
CPU, existing and new 2B MATH-500 runs (n = 4).

Period of a looped sample: at the detection position t (loopdetect: the window ids[t-64:t] already started >= 2 times),
p = (t - 64) - s, with s the most recent earlier start of the same 64-token window (the cycle length).
Model (H-period): truncating the sp heads' horizon k-fold prevents the loops whose period exceeds C / k, while a share s
of loops does not depend on these heads:  L(k) = L_base * [s + (1 - s) * F(C / k)],  F = CDF of base loop periods.
s and C are fitted (grid, least squares) on the completed doses k = 32, 256, 4096; L is then predicted for k = 2, 4, 8.
Predictions (fixed before the k = 2, 4, 8 runs and before any period of an edited run was computed):
  FP-P1 (period shift): Spearman(log k, median period) <= -0.8 over base, k2, k4, k8, k32, k256, sp4 (k = 4096), and
         periods in k256 are shorter than in base (one-sided Mann-Whitney, normal approximation, p < 0.01).
  FP-P2 (quantitative law): |L_obs - L_pred| <= 0.03 for each of k = 2, 4, 8.
  FP-P3 (control heads do not shift periods): median period of ctl4 and of ctl_inv16 >= 0.8 x base median.
  FP-P4 (lengthening does not shift periods): median period of inv16 >= 0.8 x base median.
  FP-L: "period law" if P1, P2, P3; "period shift only" if P1 and P3 without P2; "no period effect" if P1 fails;
        "other" otherwise.
  fp_analyze.py [--base-only] [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from loopdetect import W, detect, think_end

CLOSE = 248069
RUNS = {"base": ("runs/s1/m500/q2b_base", 1.0), "inv16": ("runs/f1/m500/q2b_alog_inv16", 1 / 16),
        "k2": ("runs/fp/m500/q2b_alog_k2", 2.0), "k4": ("runs/fp/m500/q2b_alog_k4", 4.0),
        "k8": ("runs/fp/m500/q2b_alog_k8", 8.0), "k32": ("runs/f1/m500/q2b_alog_k32", 32.0),
        "k256": ("runs/f1/m500/q2b_alog_k256", 256.0), "sp4": ("runs/s3b/m500/q2b_alog_sp4", 4096.0),
        "ctl4": ("runs/s3b/m500/q2b_alog_ctl4", None), "ctl_inv16": ("runs/f1/m500/q2b_alog_ctl_inv16", None)}


def period(ids, t):
    b = np.asarray(ids[:t], dtype=np.int32).tobytes()
    win = b[(t - W) * 4:t * 4]
    end = (t - 1) * 4
    while True:
        i = b.rfind(win, 0, end)
        assert i >= 0
        if i % 4 == 0:
            return (t - W) - i // 4
        end = i + len(win) - 1


def load(rel):
    p = RUN_ROOT / rel
    if json.loads((p / "run.json").read_text()).get("status") != "complete":
        return None
    by, per = {}, []
    for l in (p / "generations.jsonl").read_text().split("\n"):
        if not l:
            continue
        r = json.loads(l)
        ids = r["token_ids"]
        t = detect(ids, think_end(ids, CLOSE))
        by.setdefault(r["id"], []).append(t is not None)
        if t is not None:
            per.append(period(ids, t))
    probs = sorted(by)
    assert all(len(by[q]) == 4 for q in probs)
    return {"L_prob": np.array([np.mean(by[q]) for q in probs]), "periods": np.array(per)}


def mw_less(x, y):
    """One-sided Mann-Whitney U (x < y), normal approximation with tie correction; returns z and p."""
    from math import erf, sqrt
    allv = np.concatenate([x, y])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n2 = len(x), len(y)
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    _, cnt = np.unique(allv, return_counts=True)
    n = n1 + n2
    sd = sqrt(n1 * n2 / 12 * ((n + 1) - (cnt ** 3 - cnt).sum() / (n * (n - 1))))
    z = (u - n1 * n2 / 2) / sd
    return float(z), float(0.5 * (1 + erf(z / sqrt(2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.base_only:
        b = load(RUNS["base"][0])
        P = b["periods"]
        print({"n_loops": len(P), "L": float(b["L_prob"].mean()),
               "quantiles": {q: float(np.percentile(P, q)) for q in (5, 10, 25, 50, 75, 90, 95)}})
        return
    D = {k: load(v[0]) for k, v in RUNS.items()}
    unf = [k for k, v in D.items() if v is None]
    Pb = np.sort(D["base"]["periods"])
    F = lambda x: np.searchsorted(Pb, x, side="right") / len(Pb)
    Lb = D["base"]["L_prob"].mean()
    fit_k = [32.0, 256.0, 4096.0]
    fit_L = [D[n]["L_prob"].mean() for n in ("k32", "k256", "sp4")]
    best = None
    for s in np.linspace(0, 1, 201):
        for C in np.exp(np.linspace(np.log(1), np.log(1e7), 1401)):
            e = sum((Lb * (s + (1 - s) * F(C / k)) - L) ** 2 for k, L in zip(fit_k, fit_L))
            if best is None or e < best[0]:
                best = (e, s, C)
    _, s, C = best
    pred = lambda k: float(Lb * (s + (1 - s) * F(C / k)))
    rng = np.random.default_rng(5)
    res = {"unfinished": unf, "fit": {"s": float(s), "C": float(C), "sse": float(best[0])}, "runs": {}}
    for k, (rel, dose) in RUNS.items():
        v = D[k]
        if v is None:
            continue
        lp = v["L_prob"]
        bs = [lp[rng.integers(0, len(lp), len(lp))].mean() for _ in range(2000)]
        res["runs"][k] = {"dose": dose, "L": float(lp.mean()), "L_ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                          "n_loops": int(len(v["periods"])), "median_period": float(np.median(v["periods"])) if len(v["periods"]) else None,
                          "period_q25_q75": [float(np.percentile(v["periods"], q)) for q in (25, 75)] if len(v["periods"]) else None,
                          "L_pred": pred(dose) if dose else None}
    R = res["runs"]
    med_b = R["base"]["median_period"]
    pr = {}
    chain = [k for k in ("base", "k2", "k4", "k8", "k32", "k256", "sp4") if k in R]
    if len(chain) == 7:
        x = np.log([R[k]["dose"] for k in chain])
        y = np.array([R[k]["median_period"] for k in chain])
        rx, ry = x.argsort().argsort(), y.argsort().argsort()
        rho = float(np.corrcoef(rx, ry)[0, 1])
        z, p = mw_less(D["k256"]["periods"], D["base"]["periods"])
        res["P1_stats"] = {"spearman": rho, "mw_z": z, "mw_p": p}
        pr["FP-P1"] = rho <= -0.8 and p < 0.01
    else:
        pr["FP-P1"] = None
    pr["FP-P2"] = all(abs(R[k]["L"] - R[k]["L_pred"]) <= 0.03 for k in ("k2", "k4", "k8")) \
        if all(k in R for k in ("k2", "k4", "k8")) else None
    pr["FP-P3"] = all(R[k]["median_period"] >= 0.8 * med_b for k in ("ctl4", "ctl_inv16"))
    pr["FP-P4"] = R["inv16"]["median_period"] >= 0.8 * med_b
    if pr["FP-P1"] is None or pr["FP-P2"] is None:
        lab = "incomplete"
    elif pr["FP-P1"] and pr["FP-P2"] and pr["FP-P3"]:
        lab = "period law"
    elif pr["FP-P1"] and pr["FP-P3"]:
        lab = "period shift only"
    elif not pr["FP-P1"]:
        lab = "no period effect"
    else:
        lab = "other"
    hs = lambda v: "untested" if v is None else ("holds" if v else "fails")
    res["predictions"] = {**{k: hs(v) for k, v in pr.items()}, "FP-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/fp_analysis.json"), res)
    print(json.dumps({"fit": res["fit"], "predictions": res["predictions"],
                      "runs": {k: {kk: v[kk] for kk in ("L", "L_pred", "median_period")} for k, v in R.items()}}, indent=1))


if __name__ == "__main__":
    main()
