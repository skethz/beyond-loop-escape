#!/usr/bin/env python3
"""E3 (the project log E3 registration): build one head-set checkpoint, generate with the frozen script of its size, then
delete the checkpoint's weight file (disk). Launched through a GPU launcher by pool3.sh / pool4.sh.

  1. Build ckpt/e3/<arm>: A_log += ln 4096 at the arm's heads (float32, x_build.py's arithmetic); every other tensor
     and every non-weight file identical to the base (asserted: exactly the intended entries change). The weight
     file's SHA-256 is recorded in ckpt/e3/<arm>/build.json before generation.
  2. Generate: scripts/<gen> --model ckpt/e3/<arm> --out OUT (math500.py for 2B, frozen protocol; x_gen.py for 4B/9B,
     greedy), unchanged, in this process's GPU environment.
  3. If OUT/run.json is complete, delete ckpt/e3/<arm>/model.safetensors (rebuildable from build.json; the SHA-256
     identifies it). On failure the checkpoint is kept for inspection.
  e3_arm.py --arm NAME --out OUT [--smoke]
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

from common import RUN_ROOT, require_output, write_json

KA = "model.language_model.layers.{}.linear_attn.A_log"
DOSE = math.log(4096.0)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def build(name, arm):
    src = RUN_ROOT / arm["model"]
    out = require_output(RUN_ROOT / "ckpt/e3" / name)
    tmp = out.with_name(out.name + ".tmp")
    for d in (out, tmp):
        if d.exists():
            shutil.rmtree(d)
    tmp.mkdir(parents=True)
    base = load_file(str(src / "model.safetensors"))
    sd = dict(base)
    heads = [tuple(x) for x in arm["heads"]]
    for L in sorted({L for L, _ in heads}):
        a = base[KA.format(L)].clone()
        assert a.dtype == torch.float32, a.dtype
        for l2, h in heads:
            if l2 == L:
                a[h] = a[h] + DOSE
        sd[KA.format(L)] = a
    changed = {k: int((base[k] != sd[k]).sum()) for k in base if not torch.equal(base[k], sd[k])}
    want = {}
    for L, _ in heads:
        want[KA.format(L)] = want.get(KA.format(L), 0) + 1
    assert changed == want, (changed, want)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.endswith(".index.json"):
            shutil.copyfile(f, tmp / f.name)
    save_file(sd, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    del base, sd
    rec = {"arm": name, "base": str(src), "heads": [f"L{L}H{h}" for L, h in heads], "delta": DOSE, "changed": changed,
           "sha256": sha256(tmp / "model.safetensors"), "built_utc": datetime.now(timezone.utc).isoformat()}
    write_json(tmp / "build.json", rec)
    tmp.rename(out)
    return out, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="infrastructure check: gen with --limit 2 --max-tokens 256")
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-"):
        raise RuntimeError("launch via a GPU launcher")
    arm = json.loads((RUN_ROOT / "jobs/e3_arms.json").read_text())["arms"][args.arm]
    ckpt, rec = build(args.arm, arm)
    print(json.dumps(rec), flush=True)
    here = Path(__file__).resolve().parent
    extra = ["--limit", "2", "--max-tokens", "256"] if args.smoke else []
    rc = subprocess.run([sys.executable, "-B", str(here / arm["gen"]), "--model", str(ckpt), "--out", str(args.out), *extra],
                        cwd=str(here), env=os.environ.copy()).returncode
    run = args.out / "run.json"
    ok = rc == 0 and run.exists() and json.loads(run.read_text()).get("status") == "complete"
    if ok:
        (ckpt / "model.safetensors").unlink()
        rec.update(weights_deleted_utc=datetime.now(timezone.utc).isoformat())
        write_json(ckpt / "build.json", rec)
    print(f"gen rc={rc} complete={ok}", flush=True)
    sys.exit(0 if ok else (rc or 1))


if __name__ == "__main__":
    main()
