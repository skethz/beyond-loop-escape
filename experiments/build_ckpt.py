#!/usr/bin/env python3
"""Build edited checkpoints: base files + edited tensors cast to the base tensor dtype.

Also records, for every edit (including author full checkpoints), which base tensors differ.
CPU only.
"""
import hashlib
import json
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from common import BASE, RUN_ROOT, EDITS, require_output, write_json


def sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def diff_stats(base, new):
    d = (new.float() - base.float())
    return {"changed_entries": int((d != 0).sum()), "rel_frob": float(d.norm() / base.float().norm()),
            "shape": list(base.shape), "dtype": str(base.dtype), "edited_sha256": sha(new)}


def main(names):
    base = load_file(str(BASE / "model.safetensors"))
    report = {}
    for name in names:
        kind, src = EDITS[name]
        if kind == "model":
            other = load_file(str(src / "model.safetensors"))
            assert set(other) == set(base), name
            report[name] = {"kind": "model", "source": str(src), "tensors": {
                k: diff_stats(base[k], other[k]) for k in base if not torch.equal(base[k], other[k])}}
            continue
        out = require_output(RUN_ROOT / "ckpt" / name)
        if (out / "model.safetensors").exists():
            print(f"{name}: exists, kept", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=False)
        for f in BASE.iterdir():
            if f.is_file() and not f.name.endswith(".safetensors"):
                shutil.copyfile(f, out / f.name)
        sd = dict(base)
        tensors = {}
        files = sorted(src.glob("*.safetensors"))
        assert files, f"{name}: no edited tensors in {src}"
        for p in files:
            with safe_open(str(p), "pt") as fh:
                for k in fh.keys():
                    assert k in base, (name, k)
                    x = fh.get_tensor(k)
                    assert tuple(x.shape) == tuple(base[k].shape), (name, k)
                    new = x.to(base[k].dtype).contiguous()
                    tensors[k] = diff_stats(base[k], new)
                    sd[k] = new
        save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
        report[name] = {"kind": "tensors", "source": str(src), "tensors": tensors}
        print(f"{name}: {len(tensors)} tensors -> {out}", flush=True)
    path = require_output(RUN_ROOT / "ckpt" / "edits_manifest.json")
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(report)
    write_json(path, old)


if __name__ == "__main__":
    main(sys.argv[1:] or list(EDITS))
