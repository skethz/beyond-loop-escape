#!/usr/bin/env python3
"""HY analysis (the project log HY registration). CPU. Per run and problem: loop share (loopdetect over thinking, the model's
own </think> id) and accuracy over the run's samples; paired differences against the same model's base; problem
bootstrap (2,000, seed 41). Unfinished runs -> "untested".
  A  Qwen3.5-2B, frozen protocol MATH-500 (n = 4): base s1/m500/q2b_base; rule4 / rulectl4 (x/m500, the GDN rule);
     attnrule4 / attnrulectl4 / gdnabl4 / gdnablctl4 (hy/m500)
  B  Qwen3-4B (pure attention), greedy MATH-500 (n = 1): base / attnrule4 / attnrulectl4 (hy/g)
  C  NVIDIA-Nemotron-3-Nano-4B (Mamba2 hybrid), greedy MATH-500: base / ssmrule4 / ssmrulectl4 (hy/g)
Gates: B and C need base L >= 0.10 ("untestable (no headroom)" otherwise) and a valid rule run (check_hf_greedy_agree
>= 0.90 and check_partial_vs_full_max_abs <= 1e-3; "instrumentation failure" otherwise).
Predictions:
  HY-A1 (component swap, same model): dacc(attnrule4) CI upper < 0.5 x dacc(rule4) point.
  HY-A2 (edit type; two-sided question): "removing the GDN heads suffices" if dL(gdnabl4) CI upper < 0,
        dL(gdnabl4) <= dL(gdnablctl4) - 0.05 and dacc(gdnabl4) CI lower > 0; else "the truncation itself matters".
  HY-B1 (pure attention): dacc(attnrule4) CI upper < 0.069 (half of the 4B hybrid rule's greedy dacc, +0.138, X).
  HY-C1 (second hybrid family): dL(ssmrule4) CI upper < 0, dL(ssmrule4) <= dL(ssmrulectl4) - 0.05 and
        dacc(ssmrule4) CI lower > 0.
  HY-L: "recurrent-specific across hybrid families" (A1, B1, C1); "recurrent-specific; the second hybrid family
        fails" (A1, B1, not C1); "not recurrent-specific" (A1 or B1 fails); "incomplete" (any untested);
        an untestable or instrumentation-failed arm is named in the label.
  hy_analyze.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import RUN_ROOT, require_output, write_json
from loopdetect import detect, think_end

A = {"base": "s1/m500/q2b_base", "rule4": "x/m500/q2b_alog_rule4", "rulectl4": "x/m500/q2b_alog_rulectl4",
     "attnrule4": "hy/m500/q2b_attnrule4", "attnrulectl4": "hy/m500/q2b_attnrulectl4",
     "gdnabl4": "hy/m500/q2b_gdnabl4", "gdnablctl4": "hy/m500/q2b_gdnablctl4"}
B = {"base": "hy/g/q3_4b_base", "attnrule4": "hy/g/q3_4b_attnrule4", "attnrulectl4": "hy/g/q3_4b_attnrulectl4"}
C = {"base": "hy/g/nem4b_base", "ssmrule4": "hy/g/nem4b_ssmrule4", "ssmrulectl4": "hy/g/nem4b_ssmrulectl4"}
CLOSE = {"A": 248069, "B": 151668, "C": 13}
RULE = {"B": "hy/rule/q3_4b_attn", "C": "hy/rule/nem4b_ssm"}
NB, B1_BOUND = 2000, 0.069


def done(rel):
    p = RUN_ROOT / "runs" / rel / "run.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "complete"


def load(rel, close):
    by = {}
    for l in (RUN_ROOT / "runs" / rel / "generations.jsonl").read_text().split("\n"):
        if l:
            r = json.loads(l)
            ids = r["token_ids"]
            by.setdefault(r["id"], {})[int(r["sample"])] = {"looped": detect(ids, think_end(ids, close)) is not None,
                                                            "correct": bool(r.get("correct")),
                                                            "cut": r["finish_reason"] == "length"}
    return by


def family(runs, close, rng, unf):
    have = {k: v for k, v in runs.items() if done(v)}
    unf += [v for k, v in runs.items() if k not in have]
    if "base" not in have:
        return {}
    R = {k: load(v, close) for k, v in have.items()}
    probs = sorted(R["base"])
    per, out = {}, {}
    for k in R:
        assert sorted(R[k]) == probs, k
        per[k] = {f: np.array([np.mean([s[f] for s in R[k][p].values()]) for p in probs]) for f in ("looped", "correct", "cut")}
        out[k] = {"L": float(per[k]["looped"].mean()), "acc": float(per[k]["correct"].mean()),
                  "cut": float(per[k]["cut"].mean()), "n_samples": int(sum(len(R[k][p]) for p in probs))}
    for k in R:
        if k != "base":
            for f, tag in (("looped", "dL"), ("correct", "dacc")):
                d = per[k][f] - per["base"][f]
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NB)]
                out[k][tag] = [float(d.mean()), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
    return out


def rule_ok(rel):
    if not done(rel):
        return None
    r = json.loads((RUN_ROOT / "runs" / rel / "run.json").read_text())
    return r.get("check_hf_greedy_agree", 0) >= 0.90 and r.get("check_partial_vs_full_max_abs", 1) <= 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rng = np.random.default_rng(41)
    unf = []
    res = {"A": family(A, CLOSE["A"], rng, unf), "B": family(B, CLOSE["B"], rng, unf), "C": family(C, CLOSE["C"], rng, unf)}
    res["unfinished"] = unf
    for arm in ("B", "C"):
        if done(RULE[arm]):
            r = json.loads((RUN_ROOT / "runs" / RULE[arm] / "run.json").read_text())
            res[f"rule_{arm}"] = {k: r.get(k) for k in ("top10", "window", "ns_used", "check_hf_greedy_agree",
                                                        "check_partial_vs_full_max_abs", "check_lm_head_vs_forward_max_abs")}
    a, b, c = res["A"], res["B"], res["C"]
    st = {}
    for arm, fam in (("B", b), ("C", c)):
        ok = rule_ok(RULE[arm])
        st[arm] = ("untestable (no headroom)" if "base" in fam and fam["base"]["L"] < 0.10 else
                   "instrumentation failure" if ok is False else None)
    res["arm_status"] = st
    pr = {}
    pr["HY-A1"] = (a["attnrule4"]["dacc"][2] < 0.5 * a["rule4"]["dacc"][0]) if {"attnrule4", "rule4"} <= set(a) else None
    if {"gdnabl4", "gdnablctl4"} <= set(a):
        g = a["gdnabl4"]
        pr["HY-A2"] = ("removing the GDN heads suffices" if g["dL"][2] < 0 and g["dL"][0] <= a["gdnablctl4"]["dL"][0] - 0.05
                       and g["dacc"][1] > 0 else "the truncation itself matters")
    else:
        pr["HY-A2"] = None
    pr["HY-B1"] = st["B"] or ((b["attnrule4"]["dacc"][2] < B1_BOUND) if "attnrule4" in b else None)
    pr["HY-C1"] = st["C"] or ((c["ssmrule4"]["dL"][2] < 0 and c["ssmrule4"]["dL"][0] <= c["ssmrulectl4"]["dL"][0] - 0.05
                               and c["ssmrule4"]["dacc"][1] > 0) if {"ssmrule4", "ssmrulectl4"} <= set(c) else None)
    v = {k: pr[k] for k in ("HY-A1", "HY-B1", "HY-C1")}
    if any(x is None for x in v.values()):
        lab = "incomplete"
    elif v["HY-A1"] is False or v["HY-B1"] is False:
        lab = "not recurrent-specific"
    elif v["HY-B1"] is True:
        lab = {True: "recurrent-specific across hybrid families",
               False: "recurrent-specific; the second hybrid family fails"}.get(v["HY-C1"], "recurrent-specific; the second hybrid family not tested")
    else:
        lab = "recurrent-specific within Qwen3.5-2B; pure-attention arm not tested"
    lab += "".join(f" [{k}: {x}]" for k, x in v.items() if isinstance(x, str))
    hs = lambda x: "untested" if x is None else x if isinstance(x, str) else ("holds" if x else "fails")
    res["predictions"] = {**{k: hs(x) for k, x in pr.items()}, "HY-L": lab}
    write_json(require_output(args.out or RUN_ROOT / "results/hy_analysis.json"), res)
    brief = {t: {k: {kk: v[kk] for kk in ("L", "acc", "dL", "dacc") if kk in v} for k, v in res[t].items()} for t in "ABC"}
    print(json.dumps({"predictions": res["predictions"], "arm_status": st, "unfinished": unf, **brief}, indent=1))


if __name__ == "__main__":
    main()
