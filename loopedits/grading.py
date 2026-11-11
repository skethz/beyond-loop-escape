"""Load the grader of the evaluator released with the original edits (its file mathqa.py), unmodified.

The grader builds the prompt, extracts the answer after the thinking (or the last boxed answer when the thinking
never closes) and compares answers with math-verify. It is not redistributed here; pass its path.
"""
import importlib.util
import sys
import types


def load_grader(mathqa_path):
    module = types.ModuleType("mcqa")   # imported by the release for a diagnostic that is not used here

    def unavailable(*args, **kwargs):
        raise NotImplementedError("not used")
    module.loop_signals = unavailable
    sys.modules["mcqa"] = module
    spec = importlib.util.spec_from_file_location("released_mathqa", str(mathqa_path))
    grader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grader)
    assert grader.extract("<think>\\boxed{8}</think>\\boxed{2}")[0] == "2"
    assert grader.is_correct("\\frac{1}{2}", "0.5")
    return grader
