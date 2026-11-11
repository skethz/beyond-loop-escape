"""Decoding protocols and forced termination.

Frozen protocol: the sampling settings of the evaluator released with the original edits, unchanged.
Forced termination: a wrapper around a finished generation.
  round 0  if the thinking reached the token limit (finish reason "length", no end-of-thinking token), FORCE is appended
           and up to ANSWER_TOKENS tokens are generated;
  round 1  if a generation, original or forced, stopped at a length limit after its thinking closed and has no
           extractable answer, BOX is appended and up to BOX_TOKENS tokens are generated.
Earlier limits and loop-triggered forcing cut the plain token ids first (cut_position) and then apply the same rounds.
"""
import hashlib

from . import detector

FROZEN = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
MAX_TOKENS = 32768
SAMPLES = 4
GREEDY = {"temperature": 0.0}

FORCE = "\n</think>\n\n"
BOX = "\n\nThe final answer is $\\boxed{"
ANSWER_TOKENS = 4096
BOX_TOKENS = 64
ROUND_STRIDE = 7919
SAMPLE_STRIDE = 104729


def problem_seed(problem):
    """Per-problem seed of single-sample runs."""
    digest = hashlib.sha256(b"wsp-exp8-seed-v1\0" + problem.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7fffffff


def continuation_seed(problem, round_no, sample=0):
    """Seed of a forced continuation: distinct per round and per sample of a problem."""
    return (problem_seed(problem) + ROUND_STRIDE * (round_no + 1) + SAMPLE_STRIDE * sample) & 0x7fffffff


def needs_force(ids, finish_reason, close_id):
    """Round 0 applies: the generation hit the limit while still thinking."""
    return finish_reason == "length" and close_id not in ids


def needs_box(ids, finish_reason, close_id, prediction):
    """Round 1 applies: stopped at a length limit after the thinking closed, with no extractable answer."""
    return finish_reason == "length" and close_id in ids and not prediction


def cut_position(ids, close_id, variant, cap=None):
    """Where to cut a plain generation before forcing; None keeps the treatment of the full-limit run.

    variant "cap": cut at `cap` when the first `cap` tokens hold no end-of-thinking token and the row is longer.
    variant "loop": cut at the first loop detection inside the thinking span.
    """
    if variant == "cap":
        if len(ids) > cap and close_id not in ids[:cap]:
            return cap
        return None
    if variant == "loop":
        return detector.detect(ids, detector.think_end(ids, close_id))
    raise ValueError(variant)
