# Experiment scripts as run

These are the scripts that produced part of the files in `results/` (see `docs/reproduction.md`), kept in the form in which they were run. They are a
record, not a library: use `loopedits/` and `tools/` for new runs.

- Paths are placeholders set in `common.py` (environment variables `LOOPEDITS_MAIN` and `LOOPEDITS_RUNS`).
- Arm names are run names: `rule4` is BaseRule, `rulectl4` its matched control, `sp4` is Horizon-2B, `ctl4` its
  matched control, `sp_p50` is Horizon, `sp_p25` is n11-scale, `R3` is n867-random, `cb` is forced termination.
- Identifiers such as T67, S3f or H1 in the docstrings are internal labels of single tests.
- Where a docstring quotes the paper, it quotes the draft that was current when the script was run: "the abstract's 'at most half'" in `e3_analyze.py` is not in the submitted abstract, which says that the rule gains more than matched or random heads, and "the paper's test (i)" in `hcb_analyze.py` is the comparison with forced termination, the first check of Section 9.
- Several scripts check that they are started through a GPU launcher of the cluster they ran on; that launcher, the
  script that selects the development set, the greedy generation script used at 4B and 9B, one GPU model loader and the module `qwen_math_evaluate.py` that `math500.py`, `mathset.py` and `common.py` import are not included. That module is ours and is what the comments and docstrings call the "frozen evaluator": it holds the frozen protocol's sampling settings (listed in `configs/frozen.json`), and `math500.py` and `mathset.py` use the same data file, prompts and engine settings as it does; its `load_grader` ("the released evaluator's loader") loads the grader `mathqa.py` of the original release. `loopedits/rule.py` contains a
  loader equivalent to the GPU model loader.
- The label "untestable (no headroom)" in `hy_analyze.py` and `x_analyze.py` is the registered gate of those tests, a base loop share below 0.10. It is not the
  headroom of the paper's bound, which is the share of runs that reach the token limit. The gate closed for Qwen3-4B and Nemotron-3-Nano-4B on greedy MATH-500 (loop shares 8.6% and 1.8%);
  both also reach the limit in 2.2% of runs.

| Script | Role |
|---|---|
| `build_ckpt.py`, `build_alog.py`, `build_scale.py`, `s3_build.py`, `x_build.py`, `e7_build.py`, `e91011_build.py`, `build_q2b_rand_dirs.py` | build edited checkpoints |
| `math500.py`, `mathset.py` | plain generation under the frozen protocol |
| `cb3.py`, `s3f_cb.py`, `s3f_caps.py` | forced termination; earlier limits and loop-triggered forcing |
| `f3_rule.py` | head scores of BaseRule |
| `loopdetect.py` | loop detector |
| `*_analyze.py`, `h1x_crosstab.py`, `r1_period.py`, `fp2_cont.py`, `fp3_cont.py` | analyses and local probes |
| `e3_arm.py` | builds one head-set checkpoint and runs generation on it |
| `t40_sampler_law.py` | model loader imported by `f3_rule.py`; its sampling law (with the presence penalty of 1.5) belongs to an earlier teacher-forced test, and the local probes `fp2_cont.py` and `fp3_cont.py` sample without the penalty |
