#!/usr/bin/env python3
"""T5 dose sweep checkpoints (the project log T5). CPU.

l19c11_s<s> = base with column 11 of layer 19 mlp.down_proj multiplied by s (computed in FP32, stored in BF16).
sp_p25 is the s = -12 point of this family (its column is -11.997 x base, residual 2%).
  build_scale.py 0.5 0 -1 -3 -6 -24
"""
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

from build_ckpt import diff_stats
from common import BASE, RUN_ROOT, require_output, write_json
import json

KEY = "model.language_model.layers.19.mlp.down_proj.weight"
COL = 11


def main(scales):
    manifest_path = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    base = load_file(str(BASE / "model.safetensors"))
    for s in map(float, scales):
        name = f"l19c11_s{s:g}"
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
        W = base[KEY].float().clone()
        W[:, COL] *= s
        sd[KEY] = W.to(base[KEY].dtype).contiguous()
        if s == 0:
            sd[KEY][:, COL] = 0.0  # +0.0 exactly (avoid -0.0 from sign-preserving multiplication)
        save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
        tmp.rename(out)
        manifest[name] = {"kind": "scale", "key": KEY, "column": COL, "scale": s,
                          "tensors": {KEY: diff_stats(base[KEY], sd[KEY])}}
        write_json(manifest_path, manifest)
        print(f"{name} -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
