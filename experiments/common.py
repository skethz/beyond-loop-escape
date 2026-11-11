"""Shared paths and helpers of the experiment scripts.

Paths are placeholders. Set them through the environment before running a script:
  LOOPEDITS_MAIN   directory with the base checkpoint (models/original), the released evaluator's scripts and data
                   (scripts/, evaluator/data/, third_party/lm_understand-logs/) and the practice problems
  LOOPEDITS_RUNS   directory the scripts write to (ckpt/, runs/, results/, models/)
The development-set selection (a pseudo-random choice by a hash of each problem) is not part of this file; see
docs/reproduction.md.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

MAIN = Path(os.environ.get("LOOPEDITS_MAIN", "MAIN_ROOT"))
RUN_ROOT = Path(os.environ.get("LOOPEDITS_RUNS", "RUN_ROOT"))
BASE = MAIN / "models/original"
UPSTREAM = MAIN / "third_party/lm_understand-logs"
PRACTICE = MAIN / "practice_original"

# Released evaluation sampling; max_tokens set per call.
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

# Edits: name -> (kind, source). kind "model": full checkpoint dir; kind "tensors": dir of per-tensor safetensors.
# Run names and the paper's names: author_p10c/p25c/p50c = Pub-10/25/50, sp_p25 = n11-scale, sp_p50 = Horizon,
# def_plain_p10 = n11-rewrite, fp32_p50 = n998-rewrite, glm_p10 = GLM.
EDITS = {
    "author_p10c": ("model", MAIN / "models/p10c"),
    "author_p25c": ("model", MAIN / "models/p25c"),
    "author_p50c": ("model", MAIN / "models/p50c"),
    "fp32_p50": ("tensors", MAIN / "edits/fp32_p50"),
    "sp_p25": ("tensors", MAIN / "edits/sp_p25"),
    "sp_p50": ("tensors", MAIN / "edits/sp_p50"),
    "glm_p10": ("tensors", MAIN / "edits/glm_p10"),
    "def_plain_p10": ("tensors", MAIN / "edits/def_plain_p10"),
}


def checkpoint_path(name):
    if name == "original":
        return BASE
    kind, src = EDITS[name]
    return src if kind == "model" else RUN_ROOT / "ckpt" / name


def problem_seed(problem):
    """Identical to the released forward worker's seed."""
    digest = hashlib.sha256(b"wsp-exp8-seed-v1\0" + problem.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7fffffff


def load_grader():
    sys.path.insert(0, str(MAIN / "scripts"))
    from qwen_math_evaluate import load_grader as _lg  # the released evaluator's loader
    grader = _lg(UPSTREAM)
    assert grader.extract("<think>\\boxed{8}</think>\\boxed{2}")[0] == "2"
    assert grader.is_correct("\\frac{1}{2}", "0.5")
    return grader


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def require_output(path):
    path = Path(path).resolve()
    if RUN_ROOT.resolve() not in path.parents and path != RUN_ROOT.resolve():
        raise RuntimeError(f"refusing to write outside {RUN_ROOT}: {path}")
    return path
