#!/usr/bin/env python3
"""S3f analysis (the project log "S3f registration"): at matched token cost, does an arm (the base-only rule, or a prevention edit)
beat decoding-only forcing of the base? CPU, once, after all registered runs are complete.

Per setting s and arm a (s3f_caps.SETTINGS), rows are paired by (problem id, sample):
  arm CB32k       the existing 32k cap-and-box run of the arm (s3f_caps.SETTINGS)
  base c*(a)      runs/s3f/<s>/base/cstar_<a>: s3f_cb.py --variant cap --cap C*(a) on the base (C* from s3f_caps.json;
                  when C* = 32768 the base CB32k run itself)
  base df         runs/s3f/<s>/base/df: s3f_cb.py --variant df on the base
Registered statements (9 arms x 2 = k 18), problem-cluster bootstrap 2,000, seed 82, one index matrix per setting:
  M(s, a) = acc(arm CB32k) - acc(base c*(a)):  "beyond decoding at matched cost" if the CI lower bound > 0,
          "below decoding at matched cost" if the upper bound < 0, else "not distinguishable from decoding at matched
          cost"; replaced by "token match failed" when the realized mean tokens of base c*(a) differ from the arm's
          CB32k mean tokens by more than TOL (10%).
  D(s, a) = acc(arm CB32k) - acc(base df):  "beyond loop-triggered forcing" / "below loop-triggered forcing" /
          "not distinguishable from loop-triggered forcing" by the same CI rule.
Each statement has a 95% reading and a Bonferroni reading (alpha 0.05 / 18).
Descriptive: per arm and variant (plain, c4096, c8192, c16384, CB32k, df, c*) accuracy, mean tokens, rows cut, boxed;
token-match ratios; the base frontier (fixed caps + CB32k) linearly interpolated in mean tokens at each arm's CB32k
cost, and the arm minus that value (95% CI); the base frontier's token cost at the arm's CB32k accuracy (inverse
interpolation; none if the frontier never reaches it) and the arm's token ratio to it; df cut fraction and accuracy on
cut rows.
Checks: row sets equal across runs; s3f run.json src/cb/variant/cap as registered; copied + cut = n.
  s3f_analyze.py [--out FILE] [--selftest]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from s3f_caps import FIXED_CAPS, SETTINGS, SRC_CAP

RUNS = RUN_ROOT / "runs"
NB, SEED = 2000, 82
K_PRIMARY = 18
ALPHA_B = 0.05 / K_PRIMARY
TOL = 0.10
CAPS_FILE = RUN_ROOT / "results/s3f_caps.json"


def s3f_rel(s, a, v):
    return f"s3f/{s}/{a}/{v}"


def done(rel):
    p = RUNS / rel / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "complete"


def load_rows(rel):
    out = {}
    for l in (RUNS / rel / "generations.jsonl").read_text().split("\n"):
        if l:
            r = json.loads(l)
            out[(r["id"], r.get("sample", 0))] = r
    return out


def ci(pt, boot, alpha=0.05):
    b = np.asarray(boot, dtype=float)
    return [float(pt), float(np.percentile(b, 50 * alpha)), float(np.percentile(b, 100 - 50 * alpha))]


def reading(c, names):
    return names[0] if c[1] > 0 else (names[1] if c[2] < 0 else names[2])


M_NAMES = ("beyond decoding at matched cost", "below decoding at matched cost",
           "not distinguishable from decoding at matched cost")
D_NAMES = ("beyond loop-triggered forcing", "below loop-triggered forcing",
           "not distinguishable from loop-triggered forcing")


class Setting:
    """Rows of one setting as problem x sample matrices; bootstrap over problems."""

    def __init__(self, keys):
        pids = sorted({k[0] for k in keys})
        samples = sorted({k[1] for k in keys})
        assert len(keys) == len(pids) * len(samples)
        self.keys = [(p, s) for p in pids for s in samples]
        self.shape = (len(pids), len(samples))
        self.idx = np.random.default_rng(SEED).integers(0, len(pids), size=(NB, len(pids)))

    def mat(self, rows, f):
        assert sorted(rows) == sorted(self.keys)
        return np.array([float(f(rows[k])) for k in self.keys]).reshape(self.shape)

    def diff(self, a, b, alpha=0.05):
        d = (a - b).mean(axis=1)
        return ci(d.mean(), d[self.idx].mean(axis=1), alpha)


def plain_tokens(r):
    return r["events"][0]["t"] if r["events"] else r["length"]


def interp_at(tok, pts):
    """Base accuracy at token cost tok by linear interpolation over (tokens, acc) points sorted by tokens; None outside."""
    pts = sorted(pts)
    xs = [p[0] for p in pts]
    if tok < xs[0] or tok > xs[-1]:
        return None
    return float(np.interp(tok, xs, [p[1] for p in pts]))


def tokens_at(acc_target, pts):
    """Smallest token cost at which the piecewise-linear base frontier reaches acc_target; None if it never does."""
    pts = sorted(pts)
    if pts[0][1] >= acc_target:
        return float(pts[0][0])
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if a0 < acc_target <= a1:
            return float(t0 + (t1 - t0) * (acc_target - a0) / (a1 - a0))
    return None


def analyse_setting(s, arms, caps, check):
    base_cb = load_rows(arms["base"][1])
    S = Setting(list(base_cb))
    runs = {}                                   # (arm, variant) -> rows
    for a, (_, cbrel) in arms.items():
        runs[(a, "cb32k")] = base_cb if a == "base" else load_rows(cbrel)
        runs[(a, "plain")] = {k: {"correct": r["stage_correct"][0], "length": plain_tokens(r)}
                              for k, r in runs[(a, "cb32k")].items()}
        vs = [f"c{C}" for C in FIXED_CAPS] + ["df"]
        if a == "base":
            vs += [f"cstar_{b}" for b in arms if b != "base" and caps[b]["matched_cap"] != SRC_CAP]
        for v in vs:
            rel = s3f_rel(s, a, v)
            if not done(rel):
                continue
            run = json.loads((RUNS / rel / "run.json").read_text())
            want_cap = (caps[v[6:]]["matched_cap"] if v.startswith("cstar_") else
                        (int(v[1:]) if v.startswith("c") else None))
            ok = (Path(run["src"]) == RUNS / arms[a][0] and Path(run["cb"]) == RUNS / arms[a][1]
                  and run["variant"] == ("df" if v == "df" else "cap") and run["cap"] == want_cap)
            rows = load_rows(rel)
            ok = ok and sorted(rows) == sorted(S.keys) and \
                sum(r["copied"] for r in rows.values()) + run["scores"]["cut"] == len(rows)
            check[rel] = bool(ok)
            assert ok, rel
            runs[(a, v)] = rows
    for b in arms:
        if b != "base" and caps[b]["matched_cap"] == SRC_CAP:
            runs[("base", f"cstar_{b}")] = base_cb
    out = {"n_problems": S.shape[0], "n_samples": S.shape[1], "arms": {}}
    acc = {k: S.mat(v, lambda r: r["correct"]) for k, v in runs.items()}
    tok = {k: S.mat(v, lambda r: r["length"]) for k, v in runs.items()}
    for (a, v) in runs:
        d = out["arms"].setdefault(a, {"variants": {}})
        e = {"acc": float(acc[(a, v)].mean()), "mean_tokens": float(tok[(a, v)].mean())}
        if v not in ("plain", "cb32k"):
            rows = runs[(a, v)]
            cut = [r for r in rows.values() if not r.get("copied", True)]
            e.update(cut=len(cut), cut_frac=len(cut) / len(rows),
                     boxed=sum(any(x["kind"] == "box" for x in r["events"]) for r in cut),
                     acc_cut_rows=(float(np.mean([r["correct"] for r in cut])) if cut else None),
                     acc_cut_rows_cb32k=(float(np.mean([runs[(a, "cb32k")][(r["id"], r.get("sample", 0))]["correct"]
                                                        for r in cut])) if cut else None))
        d["variants"][v] = e
    front = [(tok[("base", v)].mean(), acc[("base", v)].mean()) for v in [f"c{C}" for C in FIXED_CAPS] + ["cb32k"]
             if ("base", v) in runs]
    for a in arms:
        if a == "base":
            continue
        r = out["arms"][a]
        cs = f"cstar_{a}"
        r["matched_cap"] = caps[a]["matched_cap"]
        if ("base", cs) in runs:
            ratio = float(tok[("base", cs)].mean() / tok[(a, "cb32k")].mean())
            m, mb = S.diff(acc[(a, "cb32k")], acc[("base", cs)]), \
                S.diff(acc[(a, "cb32k")], acc[("base", cs)], ALPHA_B)
            r["M"] = {"diff": m, "bonf": mb, "token_ratio": ratio,
                      "reading": "token match failed" if abs(ratio - 1) > TOL else reading(m, M_NAMES),
                      "reading_bonf": "token match failed" if abs(ratio - 1) > TOL else reading(mb, M_NAMES)}
        else:
            r["M"] = {"reading": "untested", "reading_bonf": "untested"}
        if ("base", "df") in runs:
            dd, db = S.diff(acc[(a, "cb32k")], acc[("base", "df")]), \
                S.diff(acc[(a, "cb32k")], acc[("base", "df")], ALPHA_B)
            r["D"] = {"diff": dd, "bonf": db, "reading": reading(dd, D_NAMES), "reading_bonf": reading(db, D_NAMES),
                      "base_df_tokens": float(tok[("base", "df")].mean()),
                      "arm_cb32k_tokens": float(tok[(a, "cb32k")].mean())}
        else:
            r["D"] = {"reading": "untested", "reading_bonf": "untested"}
        if len(front) == len(FIXED_CAPS) + 1:
            t_arm = float(tok[(a, "cb32k")].mean())
            pt = interp_at(t_arm, front)
            if pt is not None:
                boot = []
                pm = {v: (tok[("base", v)].mean(axis=1), acc[("base", v)].mean(axis=1))
                      for v in [f"c{C}" for C in FIXED_CAPS] + ["cb32k"]}
                am = (tok[(a, "cb32k")].mean(axis=1), acc[(a, "cb32k")].mean(axis=1))
                for i in S.idx:
                    f = [(t[i].mean(), c[i].mean()) for t, c in pm.values()]
                    y = interp_at(am[0][i].mean(), f)
                    if y is not None:
                        boot.append(am[1][i].mean() - y)
                r["frontier"] = {"arm_tokens": t_arm, "base_interp_acc": pt,
                                 "arm_minus_base_frontier": ci(acc[(a, "cb32k")].mean() - pt, boot),
                                 "boot_used": len(boot)}
            tb = tokens_at(float(acc[(a, "cb32k")].mean()), front)
            r.setdefault("frontier", {})["base_tokens_at_arm_acc"] = tb
            r["frontier"]["token_ratio_at_arm_acc"] = (t_arm / tb) if tb else None
    return out


def run():
    caps = json.loads(CAPS_FILE.read_text())["settings"]
    res, check, readings = {"settings": {}}, {}, {}
    for s, arms in SETTINGS.items():
        res["settings"][s] = analyse_setting(s, arms, caps[s]["arms"], check)
        for a, r in res["settings"][s]["arms"].items():
            if a != "base":
                readings[f"M_{s}_{a}"] = r["M"]["reading"]
                readings[f"D_{s}_{a}"] = r["D"]["reading"]
                readings[f"M_{s}_{a}_bonf"] = r["M"]["reading_bonf"]
                readings[f"D_{s}_{a}_bonf"] = r["D"]["reading_bonf"]
    res.update(readings=readings, checks=check)
    return res


def selftest():
    rng = np.random.default_rng(3)
    keys = [(f"p{i}", j) for i in range(200) for j in range(4)]
    S = Setting(keys)
    a = rng.random(S.shape) < 0.6
    b = a & (rng.random(S.shape) < 0.7)                      # b strictly worse
    c = S.diff(a.astype(float), b.astype(float))
    assert c[1] > 0 and reading(c, M_NAMES) == M_NAMES[0], c
    assert reading(S.diff(b.astype(float), a.astype(float)), M_NAMES) == M_NAMES[1]
    assert reading(S.diff(a.astype(float), a.astype(float)), D_NAMES) == D_NAMES[2]
    cb = S.diff(a.astype(float), b.astype(float), ALPHA_B)
    assert cb[1] <= c[1] and cb[2] >= c[2]
    rows = {k: {"correct": int(k[1] == 0), "length": 10} for k in keys}
    assert abs(S.mat(rows, lambda r: r["correct"]).mean() - 0.25) < 1e-12
    assert interp_at(150, [(100, 0.5), (200, 0.7)]) == 0.6 and interp_at(50, [(100, 0.5), (200, 0.7)]) is None
    assert plain_tokens({"events": [{"kind": "cap", "t": 32768}], "length": 33000}) == 32768
    assert plain_tokens({"events": [], "length": 1234}) == 1234
    assert tokens_at(0.6, [(100, 0.5), (200, 0.7)]) == 150.0 and tokens_at(0.4, [(100, 0.5), (200, 0.7)]) == 100.0
    assert tokens_at(0.8, [(100, 0.5), (200, 0.7)]) is None
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/s3f_analysis.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    res = run()
    res.update(seed=SEED, n_boot=NB, k_primary=K_PRIMARY, tol=TOL)
    write_json(require_output(args.out), res)
    print(json.dumps({"readings": res["readings"]}, indent=1))


if __name__ == "__main__":
    main()
