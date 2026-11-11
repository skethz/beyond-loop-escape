#!/usr/bin/env python3
"""X checkpoints (the project log X registration). CPU.
  --stage a  q2b_alog_rule4     A_log += ln 4096 at the F3 2B top-4 heads (runs/f3/2b/run.json top10[:4])
             q2b_alog_rulectl4  the same at their A_log-matched same-layer controls (s3_build's matching rule)
             q4b_col_hom        L30 mlp.down_proj column 47 := -12 * column (S4b: 4B homolog of 0.8B L19 n11, r 0.87;
                                S3's q2b_col_hom construction; FP32 arithmetic, stored in the source dtype)
  --stage b  q4b_alog_rule4 / q4b_alog_rulectl4  from runs/x/f3/4b/run.json top10[:4] (4B, controls matched in 4B)
             q9b_alog_rule4 / q9b_alog_rulectl4  the same head indices in 9B (same lineage, S4a), controls matched in 9B
Only the intended tensors change (asserted); every non-weight file is copied from the source model; manifest entries in
ckpt/edits_manifest.json. --out DIR writes DIR/run.json (status complete) for pool dependencies.
  x_build.py --stage a|b [--out DIR]
"""
import argparse
from datetime import datetime, timezone
import json
import math
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from build_ckpt import diff_stats
from common import RUN_ROOT, require_output, write_json

KA = "model.language_model.layers.{}.linear_attn.A_log"
KD = "model.language_model.layers.30.mlp.down_proj.weight"
M = {"2b": RUN_ROOT / "models/qwen35_2b_text", "4b": RUN_ROOT / "models/q4b_text", "9b": RUN_ROOT / "models/q9b_text"}
DOSE = math.log(4096.0)


def heads_of(run):
    top = json.loads((RUN_ROOT / run / "run.json").read_text())["top10"][:4]
    return [tuple(int(x) for x in re.fullmatch(r"L(\d+)H(\d+)", s).groups()) for s in top]


def matched_controls(base, heads):
    used, out = set(heads), []
    for L, h in heads:
        a = base[KA.format(L)].float()
        c = min((k for k in range(a.shape[0]) if (L, k) not in used), key=lambda k: (abs(float(a[k] - a[h])), k))
        used.add((L, c))
        out.append((L, c))
    return out


def save(name, src, base, sd, meta, manifest, mpath):
    out = require_output(RUN_ROOT / "ckpt" / name)
    if (out / "model.safetensors").exists():
        print(f"{name}: exists, kept", flush=True)
        return
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.endswith(".index.json"):
            shutil.copyfile(f, tmp / f.name)
    changed = [k for k in base if not torch.equal(base[k], sd[k])]
    save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    tmp.rename(out)
    manifest[name] = {**meta, "base": str(src), "tensors": {k: diff_stats(base[k], sd[k]) for k in changed}}
    write_json(mpath, manifest)
    print(name, {k: v["changed_entries"] for k, v in manifest[name]["tensors"].items()}, flush=True)


def alog(fam, name, heads, manifest, mpath, base):
    sd = dict(base)
    for L in sorted({L for L, _ in heads}):
        a = base[KA.format(L)].clone()
        assert a.dtype == torch.float32, a.dtype
        for l2, h in heads:
            if l2 == L:
                a[h] = a[h] + DOSE
        sd[KA.format(L)] = a
    save(name, M[fam], base, sd, {"kind": "x_alog", "heads": [f"L{L}H{h}" for L, h in heads], "delta": DOSE}, manifest, mpath)
    assert sorted(manifest[name]["tensors"]) == sorted({KA.format(L) for L, _ in heads}), manifest[name]["tensors"]
    assert all(v["changed_entries"] == sum(1 for l2, _ in heads if KA.format(l2) == k) for k, v in manifest[name]["tensors"].items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["a", "b"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    mpath = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(mpath.read_text())
    rec = {"stage": args.stage}
    if args.stage == "a":
        base = load_file(str(M["2b"] / "model.safetensors"))
        rule = heads_of("runs/f3/2b")
        ctl = matched_controls(base, rule)
        rec.update(q2b_rule=rule, q2b_ctl=ctl)
        alog("2b", "q2b_alog_rule4", rule, manifest, mpath, base)
        alog("2b", "q2b_alog_rulectl4", ctl, manifest, mpath, base)
        del base
        base = load_file(str(M["4b"] / "model.safetensors"))
        sd = dict(base)
        w = base[KD].float().clone()
        assert w.shape[1] > 47
        w[:, 47] = -12.0 * w[:, 47]
        sd[KD] = w.to(base[KD].dtype)
        save("q4b_col_hom", M["4b"], base, sd, {"kind": "x_column_scale", "key": KD, "column": 47, "scale": -12.0},
             manifest, mpath)
        assert list(manifest["q4b_col_hom"]["tensors"]) == [KD]
    else:
        rule = heads_of("runs/x/f3/4b")
        for fam in ("4b", "9b"):
            base = load_file(str(M[fam] / "model.safetensors"))
            ctl = matched_controls(base, rule)
            rec[f"q{fam}_rule"], rec[f"q{fam}_ctl"] = rule, ctl
            alog(fam, f"q{fam}_alog_rule4", rule, manifest, mpath, base)
            alog(fam, f"q{fam}_alog_rulectl4", ctl, manifest, mpath, base)
            del base
    print(rec, flush=True)
    if args.out:
        out = require_output(args.out)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run.json", {**{k: [f"L{L}H{h}" for L, h in v] if isinstance(v, list) else v for k, v in rec.items()},
                                      "status": "complete", "ended_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
