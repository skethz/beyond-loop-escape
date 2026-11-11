#!/usr/bin/env python3
"""S3 checkpoints (the project log S3): the Astra-edit homologs in Qwen3.5-2B (text-only, models/qwen35_2b_text). CPU.

  q2b_alog_sp4   A_log += ln 4096 at L12H12, L13H4, L14H7, L14H9: sp_p50's coordinates (0.8B and 2B GDN head
                 parameters correspond at equal indices; the project log S0 note). FP32 arithmetic, stored FP32.
  q2b_alog_ctl4  the same edit at A_log-matched control heads: for each sp head in turn, the not-yet-used non-sp head
                 of the same layer whose 2B A_log is nearest (ties by index) -> L12H0, L13H0, L14H1, L14H8 (asserted).
  q2b_col_hom    L19 mlp.down_proj column j_hom := -12 * w (FP32, stored BF16); j_hom = argmax_j |r(0.8B n11, 2B L19 j)|
                 from S2b (runs/s2/homolog/run.json).
  q2b_col_det    the same at j_det = argmax sep among 2B L19 neurons with AUC < 0.5 (S2a scan; the rule picks n11 in
                 0.8B's G2 scan). Not built when j_det == j_hom.
Every checkpoint: all other tensors equal to the 2B base (asserted); manifest entries in ckpt/edits_manifest.json.
  s3_build.py
"""
import json
import math
import shutil

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from build_ckpt import diff_stats
from common import RUN_ROOT, require_output, write_json

Q2B = RUN_ROOT / "models/qwen35_2b_text"
SP = [(12, 12), (13, 4), (14, 7), (14, 9)]
CTL_EXPECTED = [(12, 0), (13, 0), (14, 1), (14, 8)]
KA = "model.language_model.layers.{}.linear_attn.A_log"
KD = "model.language_model.layers.19.mlp.down_proj.weight"
SCALE = -12.0
FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "chat_template.jinja", "tokenizer.json",
         "vocab.json", "merges.txt")


def matched_controls(base):
    used, out = set(SP), []
    for L, h in SP:
        a = base[KA.format(L)].float()
        c = min((k for k in range(16) if (L, k) not in used), key=lambda k: (abs(float(a[k] - a[h])), k))
        used.add((L, c))
        out.append((L, c))
    return out


def save(name, base, sd, meta, manifest, manifest_path):
    out = require_output(RUN_ROOT / "ckpt" / name)
    if (out / "model.safetensors").exists():
        print(f"{name}: exists, kept", flush=True)
        return
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for f in FILES:
        shutil.copyfile(Q2B / f, tmp / f)
    changed = [k for k in base if not torch.equal(base[k], sd[k])]
    save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    tmp.rename(out)
    manifest[name] = {**meta, "base": str(Q2B), "tensors": {k: diff_stats(base[k], sd[k]) for k in changed}}
    write_json(manifest_path, manifest)
    print(name, {k: v["changed_entries"] for k, v in manifest[name]["tensors"].items()}, flush=True)


def main():
    manifest_path = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    base = load_file(str(Q2B / "model.safetensors"))
    ctl = matched_controls(base)
    assert ctl == CTL_EXPECTED, ctl
    for name, heads in (("q2b_alog_sp4", SP), ("q2b_alog_ctl4", ctl)):
        sd = dict(base)
        for L in sorted({L for L, _ in heads}):
            a = base[KA.format(L)].clone()
            assert a.dtype == torch.float32 and a.shape == (16,)
            for l2, h in heads:
                if l2 == L:
                    a[h] = a[h] + math.log(4096.0)
            sd[KA.format(L)] = a
        save(name, base, sd, {"kind": "q2b_alog", "heads": [f"L{L}H{h}" for L, h in heads], "delta": math.log(4096.0)},
             manifest, manifest_path)
    hom = json.loads((RUN_ROOT / "runs/s2/homolog/run.json").read_text())
    assert hom["status"] == "complete"
    j_hom = int(hom["n11_homolog_L19"]["neuron"])
    S = np.load(RUN_ROOT / "runs/s2/q2b/scan.npz")
    sep, auc = S["sep"][19], S["auc"][19]
    cand = np.where(auc < 0.5)[0]
    j_det = int(cand[np.argmax(sep[cand])])
    cols = [("q2b_col_hom", j_hom)] + ([("q2b_col_det", j_det)] if j_det != j_hom else [])
    print("j_hom", j_hom, "r", hom["n11_homolog_L19"]["r"], "j_det", j_det, "sep", float(sep[j_det]), "auc",
          float(auc[j_det]), flush=True)
    for name, j in cols:
        sd = dict(base)
        W = base[KD].float().clone()
        assert W.shape == (2048, 6144), W.shape
        W[:, j] = SCALE * W[:, j]
        sd[KD] = W.to(base[KD].dtype).contiguous()
        save(name, base, sd, {"kind": "q2b_column_scale", "key": KD, "column": j, "scale": SCALE,
                              "rule": "homolog" if name.endswith("hom") else "detector"}, manifest, manifest_path)


if __name__ == "__main__":
    main()
