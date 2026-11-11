#!/usr/bin/env python3
"""BaseRule: score every GDN head on the base model's own loop samples and print the four selected heads. GPU.

  select_heads.py --model BASE_DIR --generations RUN_DIR/generations.jsonl --out OUT_DIR
The generations file comes from tools/generate.py on the base model (plain run, token ids kept).
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loopedits import edits, rule  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--generations", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--samples", type=int, default=rule.N_SAMPLES)
    args = ap.parse_args()
    import numpy as np
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    close_id = tok.convert_tokens_to_ids("</think>")
    samples = rule.select_samples(args.generations, close_id, args.samples)
    assert len(samples) == args.samples, f"only {len(samples)} qualifying loop samples"
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    model = rule.load_model(args.model.resolve(strict=True), args.device)
    scores, gdn, diag = rule.score_heads(model, samples, progress=lambda n, t: print(n, t, flush=True))
    ranked = rule.rank_heads(scores, gdn)
    np.savez_compressed(args.out / "scores.npz", scores=scores, gdn=np.array(gdn))
    run = {"model": str(args.model), "samples": [[s["id"], s["sample"]] for s in samples],
           "onsets": [s["onset"] for s in samples], "selected": edits.format_heads(ranked[:rule.N_SELECT]),
           "top10": edits.format_heads(ranked[:10]), "wall_seconds": time.monotonic() - t0, **diag}
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
