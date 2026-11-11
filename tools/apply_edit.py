#!/usr/bin/env python3
"""Write an edited copy of a checkpoint. CPU.

  apply_edit.py --model BASE_DIR --out OUT_DIR --edit horizon [--heads L12H12,L13H4,L14H7,L14H9] [--factor 4096]
  apply_edit.py --model BASE_DIR --out OUT_DIR --edit scale-column --layer 19 --column 11 --scale -12
  apply_edit.py --model BASE_DIR --out OUT_DIR --edit random-column --layer 19 --column 867 --scale -24 --seed 89003
  apply_edit.py --model BASE_DIR --out OUT_DIR --edit zero-heads --heads L12H12,L13H4,L14H7,L14H9
  apply_edit.py --model BASE_DIR --out OUT_DIR --edit matched-control --heads L12H12,L13H4,L14H7,L14H9 [--factor 4096]
  apply_edit.py --model BASE_DIR --out OUT_DIR --name horizon          (an entry of edits/manifest.json)
BASE_DIR holds model.safetensors and the tokenizer/config files; they are copied unchanged.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loopedits import edits  # noqa: E402

MANIFEST = Path(__file__).resolve().parent.parent / "edits" / "manifest.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--edit", choices=["horizon", "scale-column", "random-column", "zero-heads", "matched-control"])
    ap.add_argument("--name", help="entry of edits/manifest.json; overrides the other edit arguments")
    ap.add_argument("--size", help="model size key of a manifest entry that lists several (0.8B, 2B, 4B, 9B)")
    ap.add_argument("--heads")
    ap.add_argument("--factor", type=float, default=edits.HORIZON_FACTOR)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--column", type=int)
    ap.add_argument("--scale", type=float)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    if args.name:
        entry = json.loads(MANIFEST.read_text())["edits"][args.name]
        spec = entry["by_size"][args.size] if "by_size" in entry else entry
        args.edit = entry["operation"]
        for k in ("heads", "factor", "layer", "column", "scale", "seed"):
            if k in spec:
                setattr(args, k, ",".join(spec[k]) if k == "heads" else spec[k])
    assert args.edit, "give --edit or --name"
    from safetensors.torch import load_file, save_file
    base = load_file(str(args.model / "model.safetensors"))
    heads = edits.parse_heads(args.heads) if args.heads else None
    if args.edit == "horizon":
        new = edits.divide_horizon(base, heads or edits.HORIZON_HEADS, args.factor)
    elif args.edit == "matched-control":
        heads = edits.matched_controls(base, heads or edits.HORIZON_HEADS)
        new = edits.divide_horizon(base, heads, args.factor)
    elif args.edit == "scale-column":
        new = edits.scale_column(base, args.layer, args.column, args.scale)
    elif args.edit == "random-column":
        new = edits.random_direction_column(base, args.layer, args.column, args.scale, args.seed)
    else:
        new = edits.zero_heads(base, heads)
    args.out.mkdir(parents=True, exist_ok=False)
    for f in args.model.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copyfile(f, args.out / f.name)
    save_file(new, str(args.out / "model.safetensors"), metadata={"format": "pt"})
    record = {"edit": args.edit, "name": args.name, "heads": edits.format_heads(heads) if heads else None,
              "factor": args.factor if args.edit in ("horizon", "matched-control") else None, "layer": args.layer,
              "column": args.column, "scale": args.scale, "seed": args.seed,
              "changed": edits.changed_tensors(base, new)}
    (args.out / "edit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
