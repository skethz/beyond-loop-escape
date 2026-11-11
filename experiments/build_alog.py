#!/usr/bin/env python3
"""T67 checkpoints (the project log T67): dissect sp_p50, which adds ln 4096 to A_log of four GDN heads. CPU.

HEADS = L12H12, L13H4, L14H7, L14H9 (the diff of sp_p50 against the base; nothing else differs).
  alog_in_<h>        base with head h's A_log set to sp_p50's value (one head erased)
  alog_loo_<h>       sp_p50 with head h's A_log restored to the base value (three heads erased)
  alog_all4_k<k>     base with A_log += ln k on all four heads, k in 4, 32, 256 (k = 4096 is sp_p50)
  gdnabl_all4        base with the four heads removed: their 128 input columns of linear_attn.out_proj set to 0
A_log stays FP32 (its stored dtype). Before building, sp_p50's tensors are checked to differ from the base exactly at
HEADS, by ln 4096 to within 1e-3.
  build_alog.py
"""
import json
import math
import shutil

import torch
from safetensors.torch import load_file, save_file

from build_ckpt import diff_stats
from common import BASE, RUN_ROOT, checkpoint_path, require_output, write_json

HEADS = [(12, 12), (13, 4), (14, 7), (14, 9)]
KA = "model.language_model.layers.{}.linear_attn.A_log"
KO = "model.language_model.layers.{}.linear_attn.out_proj.weight"
HD = 128


def hname(l, h):
    return f"L{l}H{h}"


def main():
    manifest_path = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    base = load_file(str(BASE / "model.safetensors"))
    sp = load_file(str(checkpoint_path("sp_p50") / "model.safetensors"))
    changed = [k for k in base if not torch.equal(base[k], sp[k])]
    assert sorted(changed) == sorted({KA.format(l) for l, _ in HEADS}), changed
    for l in {l for l, _ in HEADS}:
        d = sp[KA.format(l)].float() - base[KA.format(l)].float()
        nz = sorted(d.nonzero().flatten().tolist())
        assert nz == sorted(h for ll, h in HEADS if ll == l), (l, nz)
        assert all(abs(d[h].item() - math.log(4096)) < 1e-3 for h in nz), d
        assert base[KA.format(l)].dtype == torch.float32
    specs = {}
    for l, h in HEADS:
        specs[f"alog_in_{hname(l, h)}"] = {KA.format(l): [(h, "sp")]}
        specs[f"alog_loo_{hname(l, h)}"] = {}
        for ll, hh in HEADS:
            if (ll, hh) != (l, h):
                specs[f"alog_loo_{hname(l, h)}"].setdefault(KA.format(ll), []).append((hh, "sp"))
    for k in (4, 32, 256):
        sp_k = {}
        for l, h in HEADS:
            sp_k.setdefault(KA.format(l), []).append((h, math.log(k)))
        specs[f"alog_all4_k{k}"] = sp_k
    specs["gdnabl_all4"] = {}
    for l, h in HEADS:
        specs["gdnabl_all4"].setdefault(KO.format(l), []).append((h, "zero"))
    for name, spec in specs.items():
        out = require_output(RUN_ROOT / "ckpt" / name)
        if (out / "model.safetensors").exists():
            print(f"{name}: exists, kept", flush=True)
            continue
        tmp = out.with_name(out.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for f in BASE.iterdir():
            if f.is_file() and not f.name.endswith(".safetensors"):
                shutil.copyfile(f, tmp / f.name)
        sd = dict(base)
        for key, ops in spec.items():
            t = base[key].clone()
            for h, op in ops:
                if op == "sp":
                    t[h] = sp[key][h]
                elif op == "zero":
                    assert t.shape[1] == 16 * HD, t.shape
                    t[:, h * HD:(h + 1) * HD] = 0
                else:
                    t[h] = (base[key][h].double() + op).to(t.dtype)
            sd[key] = t.contiguous()
        save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
        tmp.rename(out)
        manifest[name] = {"kind": "alog_dissection", "spec": {k: [[h, op] for h, op in v] for k, v in spec.items()},
                          "tensors": {k: diff_stats(base[k], sd[k]) for k in spec}}
        write_json(manifest_path, manifest)
        print(name, {k: v["changed_entries"] for k, v in manifest[name]["tensors"].items()}, flush=True)


if __name__ == "__main__":
    main()
