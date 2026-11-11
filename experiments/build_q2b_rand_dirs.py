#!/usr/bin/env python3
"""T90 checkpoints (the project log T90): 2B L19 mlp.down_proj column 867 := w + (s - 1) |w| r_k for s = -24 and k = 1..3, with
T89's fixed random unit vectors r_k (torch.Generator seed 89000 + k, randn float32 of w's shape, normalized; exactly as
t89_probe.py). The per-position write size equals that of q2b_col_hom_s-24 (column := -24 w, S3c). FP32 arithmetic,
stored BF16; every other tensor equals the 2B base (asserted via the manifest's changed-tensor list). CPU.
  build_q2b_rand_dirs.py
"""
import json

import torch
from safetensors.torch import load_file

from common import RUN_ROOT, require_output, write_json
from s3_build import KD, Q2B, save

J, S, KS = 867, -24.0, (1, 2, 3)


def main():
    manifest_path = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    base = load_file(str(Q2B / "model.safetensors"))
    w = base[KD][:, J].float()
    wn = float(w.norm())
    checks = {}
    for k in KS:
        g = torch.Generator().manual_seed(89000 + k)
        r = torch.randn(w.shape, generator=g, dtype=torch.float32)
        r = r / r.norm()
        name = f"q2b_col_r{k}_s{int(S)}"
        sd = dict(base)
        W = base[KD].float().clone()
        W[:, J] = w + (S - 1) * wn * r
        sd[KD] = W.to(base[KD].dtype).contiguous()
        save(name, base, sd, {"kind": "q2b_column_random_direction", "key": KD, "column": J, "scale": S,
                              "seed": 89000 + k, "rule": "T89 random direction with the write size of s * w"},
             manifest, manifest_path)
        assert list(manifest[name]["tensors"]) == [KD], manifest[name]["tensors"].keys()
        col = sd[KD][:, J].float()
        checks[name] = {"delta_norm_over_target": float((col - w).norm() / (abs(S - 1) * wn)),
                        "cos_delta_minus_r": float(torch.dot(col - w, -r) / (col - w).norm()),
                        "other_columns_equal": bool(torch.equal(torch.cat([sd[KD][:, :J], sd[KD][:, J + 1:]], 1),
                                                                torch.cat([base[KD][:, :J], base[KD][:, J + 1:]], 1)))}
        print(name, checks[name], flush=True)
    write_json(require_output(RUN_ROOT / "runs/t90/build_checks.json"), checks)


if __name__ == "__main__":
    main()
