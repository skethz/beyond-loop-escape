#!/usr/bin/env python3
"""S3f (the project log "S3f registration"): settings, arms and token-matched forcing caps. CPU, before any S3f generation.

For each setting and each non-base arm, the matched cap C* is the smallest thinking budget at which the base, forced as
in cb2.py, is expected to generate on average as many tokens as the arm does with the existing 32k cap-and-box forcing
(its CB run). Only token counts enter: the base plain run's thinking lengths, the base CB run's mean forced-answer length
(tokens after the forcing string on capped runs) and the arm CB run's mean length. No correctness field is read.
  expected T_base(C) = mean over base rows of: C + n_force + a_bar   if the first C tokens hold no </think> and len > C
                                               length in the base CB run   otherwise
  s3f_caps.py [--out FILE]
"""
import argparse
import json
from pathlib import Path

from common import RUN_ROOT, require_output, write_json

RUNS = RUN_ROOT / "runs"
# setting -> arm -> (plain run, existing 32k CB run), relative to runs/. "base" first.
SETTINGS = {
    "oly_9b": {"base": ("s1y/olympiad/q9b", "s1y/olympiadcb/q9b"),
               "rule4": ("h1/olympiad/q9b_alog_rule4", "hcb/olympiadcb/q9b_alog_rule4")},
    "oly_4b": {"base": ("s1y/olympiad/q4b", "s1y/olympiadcb/q4b"),
               "rule4": ("h1/olympiad/q4b_alog_rule4", "hcb/olympiadcb/q4b_alog_rule4")},
    "oly_2b": {"base": ("s1y/olympiad/q2b", "s1y/olympiadcb/q2b"),
               "rule4": ("h1/olympiad/q2b_alog_rule4", "hcb/olympiadcb/q2b_alog_rule4")},
    "m500_2b": {"base": ("s1/m500/q2b_base", "s1/m500cb/q2b_base"),
                "rule4": ("x/m500/q2b_alog_rule4", "e3cb/m500cb/q2b_alog_rule4"),
                "sp4": ("s3b/m500/q2b_alog_sp4", "s3b/m500cb/q2b_alog_sp4")},
    "m500_08": {"base": ("m500/original", "m500cb/original"),
                "rule4": ("e7/m500/q08_alog_rule4", "e7/m500cb/q08_alog_rule4"),
                "sp_p50": ("m500/sp_p50", "m500cb/sp_p50")},
    "m500g_9b": {"base": ("x/g/q9b_base", "s4g/cb/q9b_base"),
                 "rule4": ("x/g/q9b_alog_rule4", "s4g/cb/q9b_alog_rule4")},
    "m500g_4b": {"base": ("x/g/q4b_base", "s4g/cb/q4b_base"),
                 "rule4": ("x/g/q4b_alog_rule4", "s4g/cb/q4b_alog_rule4")},
}
FIXED_CAPS = (4096, 8192, 16384)
SRC_CAP = 32768
MIN_CAP = 256
FORCE = "\n</think>\n\n"            # cb2.py's FORCE


def rows(rel, fields):
    out = []
    with (RUNS / rel / "generations.jsonl").open() as fh:
        for l in fh:
            if l.strip():
                r = json.loads(l)
                out.append({k: r.get(k) for k in fields})
    return out


def key(r):
    return (r["id"], r.get("sample", 0))


def expected_tokens(C, te, ln, cbl, nf, abar):
    tot = 0.0
    for t, n, c in zip(te, ln, cbl):
        tot += (C + nf + abar) if (t >= C and n > C) else c
    return tot / len(te)


def matched_cap(target, te, ln, cbl, nf, abar):
    f = lambda C: expected_tokens(C, te, ln, cbl, nf, abar)
    if f(SRC_CAP) <= target:
        return SRC_CAP, "base CB at 32k is not more expensive"
    if f(MIN_CAP) >= target:
        return MIN_CAP, "below the cap range"
    lo, hi = MIN_CAP, SRC_CAP                      # f(lo) < target <= f(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi, "matched"


def run():
    from transformers import AutoTokenizer
    res = {"settings": {}, "fixed_caps": FIXED_CAPS, "src_cap": SRC_CAP}
    for s, arms in SETTINGS.items():
        plain = {a: json.loads((RUNS / p / "run.json").read_text()) for a, (p, _) in arms.items()}
        cbrun = {a: json.loads((RUNS / c / "run.json").read_text()) for a, (_, c) in arms.items()}
        for a in arms:
            assert plain[a]["status"] == "complete" and cbrun[a]["status"] == "complete", (s, a)
            assert Path(cbrun[a]["src"]) == RUNS / arms[a][0], (s, a, cbrun[a]["src"])
            assert plain[a]["sampling"]["max_tokens"] == SRC_CAP
        tok = AutoTokenizer.from_pretrained(plain["base"]["checkpoint"], local_files_only=True)
        close_id = tok.convert_tokens_to_ids("</think>")
        nf = len(tok.encode(FORCE, add_special_tokens=False))
        bp = {key(r): r for r in rows(arms["base"][0], ("id", "sample", "token_ids"))}
        bc = {key(r): r for r in rows(arms["base"][1], ("id", "sample", "length", "events"))}
        assert sorted(bp) == sorted(bc), s
        ks = sorted(bp)
        te = [bp[k]["token_ids"].index(close_id) if close_id in bp[k]["token_ids"] else len(bp[k]["token_ids"])
              for k in ks]
        ln = [len(bp[k]["token_ids"]) for k in ks]
        cbl = [bc[k]["length"] for k in ks]
        capped = [bc[k] for k in ks if any(e["kind"] == "cap" for e in bc[k]["events"])]
        abar = (sum(r["length"] - [e["t"] for e in r["events"] if e["kind"] == "cap"][0] - nf for r in capped)
                / len(capped)) if capped else 0.0
        out = {"close_id": close_id, "n_force": nf, "a_bar": abar, "n_rows": len(ks), "n_base_capped": len(capped),
               "base_cb_tokens": sum(cbl) / len(cbl),
               "fixed_cap_expected_tokens": {str(C): expected_tokens(C, te, ln, cbl, nf, abar) for C in FIXED_CAPS},
               "arms": {}}
        for a in arms:
            if a == "base":
                continue
            ac = rows(arms[a][1], ("id", "sample", "length"))
            assert sorted(key(r) for r in ac) == ks, (s, a)
            target = sum(r["length"] for r in ac) / len(ac)
            C, note = matched_cap(target, te, ln, cbl, nf, abar)
            out["arms"][a] = {"arm_cb_tokens": target, "matched_cap": C, "note": note,
                              "expected_base_tokens": expected_tokens(C, te, ln, cbl, nf, abar)}
        res["settings"][s] = out
        print(s, json.dumps({a: (v["matched_cap"], round(v["arm_cb_tokens"]), v["note"]) for a, v in out["arms"].items()}),
              "fixed", {k: round(v) for k, v in out["fixed_cap_expected_tokens"].items()}, flush=True)
    return res


def selftest():
    te, ln, cbl = [100, 5000, 9000, 40000], [120, 6000, 9500, 32768], [120, 6000, 9500, 33000]
    assert expected_tokens(SRC_CAP, te, ln, cbl, 4, 200) == sum(cbl) / 4
    C, note = matched_cap(sum(cbl) / 4 - 5000, te, ln, cbl, 4, 200)
    assert note == "matched" and expected_tokens(C, te, ln, cbl, 4, 200) >= sum(cbl) / 4 - 5000 > \
        expected_tokens(C - 1, te, ln, cbl, 4, 200), C
    assert matched_cap(10 ** 6, te, ln, cbl, 4, 200)[1] == "base CB at 32k is not more expensive"
    assert matched_cap(1, te, ln, cbl, 4, 200)[1] == "below the cap range"
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN_ROOT / "results/s3f_caps.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    write_json(require_output(args.out), run())


if __name__ == "__main__":
    main()
