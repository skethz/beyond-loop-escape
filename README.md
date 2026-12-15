# Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in LLM Weight-Space Editing

Code, edit definitions, analysis outputs and machine-checked proofs for the paper. The repository lets a reader
rebuild the horizon edits that prevent reasoning loops in Qwen3.5 models, run them under the paper's decoding protocols with
and without forced termination, and recompute the reported comparisons.

By **Seungki Hong** and **Taekwang Jang**<br>
ETH AI Center, ETH Zurich

[![arXiv](https://img.shields.io/badge/arXiv-2612.19633-D97757?logo=arxiv)](https://arxiv.org/abs/2612.19633)
[![Code](https://img.shields.io/badge/Code-GitHub-D97757?logo=github)](https://github.com/skethz/beyond-loop-escape)
[![Figures](https://img.shields.io/badge/Figures-13-D97757)](figures/)
[![Results](https://img.shields.io/badge/Results-Tables-D97757)](#results)
[![Proofs](https://img.shields.io/badge/Proofs-Lean%204%20%7C%20Rocq-D97757)](proofs/)

> **Abstract:** Language-model agents can now edit the weights of another network directly, without an optimizer. On a small reasoning model, such edits end or prevent many of the repetition loops that run its thinking to the token limit, and they raise its benchmark accuracy. A benchmark gain, however, does not show what an edit changed: forcing runs that reach the token limit to answer raises accuracy by itself, so an edit that merely ends loops can score well. We therefore ask what each edit changes, and whether its gain survives forced termination and transfers to other models. To answer, we run tests whose predictions we registered in advance: random and matched control edits, a verbatim-copying probe, forced termination of each edit and its base, and evaluation on held-out problems and other models. The edits fall into two classes. Escape edits hijack a late MLP neuron that detects repetition, and random writes to it also end loops. Because the neuron cannot tell a loop from legitimate copying, an escape edit halves verbatim copying; its benefit also did not transfer to the other models we tested. A prevention edit instead changes four scalars: it truncates the decay horizon of four recurrent Gated DeltaNet heads. A rule that selects such heads from the base model alone raises MATH-500 accuracy by about 14 points in 2B-, 4B- and 9B-parameter models of the same family, more than matched or random heads, and also gains on held-out OlympiadBench, without reducing copying. Under forced termination, however, this gain stays detectable in only one of the four settings we tested. A theoretical account bounds what any edit that acts only on loops can gain. Edits that fix the same symptom can thus differ in mechanism, cost and transfer; telling them apart requires interventions, not scores.

<p align="center">
  <img src="figures/overview.png" width="560" alt="The paper at a glance: background, challenge, question, approach and results">
</p>

*The paper at a glance. An agent edits the weights of a small reasoning model; the score alone does not show what the
edit did. Escape edits end loops through a repetition-detector neuron; the prevention edit Horizon changes the decay parameter
of four recurrent heads.*

## 📑 Contents

1. [Environment](#environment)
2. [Installation](#installation)
3. [Edits](#edits)
4. [Applying an edit](#applying-an-edit)
5. [Selecting heads with BaseRule](#baserule)
6. [Generation and forced termination](#generation)
7. [Evaluation and analysis](#evaluation)
8. [Results](#results)
9. [Figures](#figures)
10. [Proofs](#proofs)
11. [Repository layout](#layout)
12. [Reproducibility](#reproducibility)
13. [Citation](#citation)

## <a name="environment"></a> 📢 Environment

- Python 3 with PyTorch, safetensors and transformers for the edits, the head selection and the tests.
- vLLM and math-verify on a CUDA GPU for generation and grading. Generation serves the model in bfloat16.
- Lean 4 (toolchain in `proofs/lean/lean-toolchain`) and the Rocq Prover 9.3.0 for the proofs.
- Package versions are not pinned in this repository.

## <a name="installation"></a> ⚙️ Installation

```bash
pip install -r requirements.txt          # edits, analysis, figures, tests
pip install -r requirements-gpu.txt      # generation and grading
python -m pytest -q tests                # CPU, no model download
```

The checkpoints are the public Qwen3.5 models (0.8B, 2B, 4B, 9B). A checkpoint directory must hold
`model.safetensors` with tensor names starting `model.language_model.` and the tokenizer and config files.
Grading uses `mathqa.py` and the data files of the evaluator released with the original edits; pass their paths to the
tools. They are not redistributed here.

## <a name="edits"></a> 🧬 Edits

[`edits/manifest.json`](edits/manifest.json) lists the named edits: six as an exact change to the base checkpoint (the five
marked "yes" below and Horizon at other divisors, `horizon-dose`), which `tools/apply_edit.py --name` builds (`baserule`
with `--size`, `horizon-dose` with `--factor`), and the other six by the site of the change. Changes that `tools/apply_edit.py`
builds with `--edit` alone (head removal, matched controls, other column writes) have no entry. No weights are
distributed.

| Name | Model | Change | Built by this repository |
|---|---|---|---|
| Horizon | 0.8B | `A_log` + ln 4096 at L12H12, L13H4, L14H7, L14H9 (four scalars) | yes |
| Horizon-2B | 2B | the same change at the same indices | yes |
| BaseRule | 0.8B / 2B / 4B / 9B | `A_log` + ln 4096 at four heads chosen from the base model | yes |
| n11-scale | 0.8B | column 11 of the layer-19 MLP down-projection × (−12); the reported runs used the editor's tensor, −11.997 × the base column (2% residual) | yes |
| n867-random | 2B | a random direction of matching size written at column 867 of layer 19 | yes |
| n11-rewrite, n998-rewrite, GLM | 0.8B | columns or tensors written by an editor | no (tensors not included) |
| Pub-10, Pub-25, Pub-50 | 0.8B | the edits of the original release | no (see that release) |

BaseRule's heads: 0.8B L12H12, L4H11, L13H13, L14H6; 2B L14H9, L17H13, L17H8, L12H12; 4B L17H6, L21H7, L4H9, L2H23;
9B uses the 4B indices; run on the 9B base itself the rule selects L4H9, L21H7, L17H6, L10H16.

## <a name="applying-an-edit"></a> 🔧 Applying an edit

```bash
# Horizon on the 0.8B base
python tools/apply_edit.py --model /path/Qwen3.5-0.8B --out ckpt/horizon --name horizon

# BaseRule on another size, and its matched control
python tools/apply_edit.py --model /path/Qwen3.5-4B --out ckpt/rule_4b --name baserule --size 4B
python tools/apply_edit.py --model /path/Qwen3.5-4B --out ckpt/rule_4b_ctl --edit matched-control \
    --heads L17H6,L21H7,L4H9,L2H23

# other divisors, a column scaling, removing heads
python tools/apply_edit.py --model /path/Qwen3.5-2B --out ckpt/h_div32 --edit horizon --factor 32
python tools/apply_edit.py --model /path/Qwen3.5-0.8B --out ckpt/n11_scale --name n11-scale
python tools/apply_edit.py --model /path/Qwen3.5-2B --out ckpt/removed --edit zero-heads --heads L14H9,L17H13,L17H8,L12H12
```

Each output directory is a complete checkpoint with an `edit.json` that lists the changed tensors and entry counts.

## <a name="baserule"></a> 📐 Selecting heads with BaseRule

```bash
python tools/generate.py --model /path/Qwen3.5-2B --data math500.jsonl --grader mathqa.py --out runs/base_2b
python tools/select_heads.py --model /path/Qwen3.5-2B --generations runs/base_2b/generations.jsonl --out runs/rule_2b
```

The rule truncates one head at a time and scores it by the change in the log-probability of the actual next token in
the first 64 tokens after loop onset, minus the change in a control window before the loop, on the first 16 base
generations that loop with onset between 2,048 and 8,192 tokens (in the paper, the 4B and 9B selections read the bases' greedy runs, and the 27B selections use the window from 1,024 to 16,384 tokens). The four most negative heads are selected. It needs no
edit, no editor output and no correctness label, only the base model and its loop samples.

<p align="center">
  <img src="figures/method_rule_col.png" width="520" alt="The head-selection rule">
</p>

## <a name="generation"></a> 🚀 Generation and forced termination

```bash
# frozen protocol: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, 32,768 tokens, four samples
python tools/generate.py --model ckpt/rule_2b --data math500.jsonl --grader mathqa.py --out runs/rule_2b_plain
# greedy variant used for 4B and 9B on MATH-500: temperature 0, no presence penalty, one sample
python tools/generate.py --model ckpt/rule_4b --data math500.jsonl --grader mathqa.py --out runs/rule_4b_plain --greedy

# forced termination of a finished run, at its own limit, at an earlier limit, or at the first detected loop
python tools/force.py --src runs/rule_2b_plain --grader mathqa.py --out runs/rule_2b_forced
python tools/force.py --src runs/base_2b --grader mathqa.py --out runs/base_2b_cap16k --cap 16384
python tools/force.py --src runs/base_2b --grader mathqa.py --out runs/base_2b_atloop --at-loop
```

Forced termination closes the thinking of a run that reached the token limit and generates an answer of up to 4,096
tokens; a run that then stops at a length limit with no extractable answer gets a boxed-answer cue and up to 64 tokens.
The settings are in [`configs/`](configs/).

<p align="center">
  <img src="figures/measure.png" width="520" alt="Loop detector and forced termination">
</p>

## <a name="evaluation"></a> 🧩 Evaluation and analysis

```bash
python tools/analyze.py --base runs/base_2b --arm runs/rule_2b_plain \
    --base-forced runs/base_2b_forced --arm-forced runs/rule_2b_forced --close-id <id of the end-of-thinking token>
```

The tool reports the loop share (64-token window seen a third time, checked every 32 tokens), accuracy and tokens, and
paired differences with 95% problem-bootstrap intervals. Many intervals of the paper were computed by the scripts in
[`experiments/`](experiments/); their outputs are in [`results/`](results/).

## <a name="results"></a> 📈 Results

All numbers are those of the paper or of its result files. Changes are in percentage points from the base of the same model; brackets are
95% problem-bootstrap intervals.

### Qwen3.5-0.8B on MATH-500 (frozen protocol, 2,000 samples)

| Condition | Accuracy |
|---|---:|
| Base | 8.6% |
| Pub-50 | 49.6% |
| Horizon | 49.7% |
| Base under forced termination | 55.4% |
| Horizon under forced termination, against the forced base | +9.1 ± 1.1 |
| n11-scale under forced termination, against the forced base | −3.2 ± 1.0 |

### BaseRule on MATH-500

| Size | Decoding | Δ loop share | Δ accuracy | Matched control Δ accuracy | Forced: BaseRule − base |
|---|---|---:|---:|---:|---:|
| 0.8B | frozen | −23.8 | +28.7 [25.8, 31.7] | −2.4 | +7.2 [5.3, 9.3] |
| 2B | frozen | −12.8 | +14.4 [12.0, 16.9] | −0.4 | +1.4 [0.0, 2.7] |
| 4B | greedy | −23.8 | +13.8 [9.6, 17.8] | −2.0 | −2.0 [−3.8, −0.2] |
| 9B | greedy, 4B indices | −22.2 | +14.2 [10.4, 17.8] | +7.0 | −0.2 [−1.4, 1.0] |
| 9B | greedy, selected on 9B | −23.6 | +15.8 [11.8, 19.2] | +6.2 | 0.0 [−1.2, 1.2] |

Under the frozen protocol the 4B and 9B models reach the token limit on 2–3% of MATH-500 samples, and BaseRule changes
accuracy by +0.5 [−0.6, 1.4] and +1.3 [0.5, 2.1] there.

### Decoding and selection data for BaseRule on MATH-500

Gain of BaseRule over the base, with the base loop share in parentheses. The 9B rows use the 4B indices.

| Size | Frozen protocol | Temperature 0.6, no presence penalty | Greedy |
|---|---:|---:|---:|
| 4B | +0.5 [−0.6, 1.4] (2.7%) | +4.9 [3.2, 6.5] (23.0%) | +13.8 [9.8, 18.2] (45.8%) |
| 9B | +1.3 [0.5, 2.1] (2.2%) | +7.1 [5.6, 8.7] (16.6%) | +14.2 [10.4, 18.0] (32.8%) |

Heads chosen from MATH-500 loops (as in the paper) or from OlympiadBench loops (frozen-protocol runs; the 4B MATH-500 loops are greedy); one of four heads is shared at each size.

| Size | MATH-500 loops | OlympiadBench loops | Difference |
|---|---:|---:|---:|
| 2B (frozen) | +14.4 [12.1, 16.8] | +9.4 [7.3, 11.7] | −5.0 [−6.7, −3.2] |
| 4B (greedy) | +13.8 [9.6, 18.2] | +7.8 [3.2, 12.4] | −6.0 [−10.0, −2.2] |

Each analysis draws its own bootstrap, so the interval of a gain that appears in two tables can differ by up to 0.4 points.

### What truncation acts through (MATH-500, frozen protocol)

Loop share / accuracy with the Horizon heads truncated, with the truncation kept but each head's normalised output
restored to its mean base size, and with the full-memory output scaled by 1/8.

| Size | Base | Truncation | Truncation, output size restored | Output × 1/8 |
|---|---:|---:|---:|---:|
| 0.8B | 0.908 / 8.6% | 0.524 / 49.7% | 0.944 / 4.7% | 0.528 / 47.3% |
| 2B | 0.302 / 67.3% | 0.143 / 83.5% | 0.595 / 41.1% | 0.147 / 82.5% |

Restoring the output size undoes the whole loop reduction (share undone 1.10 [1.05, 1.14] at 0.8B, 2.83 [2.47, 3.31] at
2B); at BaseRule's heads at 4B and 9B (greedy OlympiadBench, record row R10) it undoes 0.29 [−0.53, 0.87] and
0.36 [0.20, 0.51] of it, and with the output held at its mean base size the divisor 4096 still removes 7.4 [3.3, 11.7] and
13.6 [9.2, 18.0] points more loops than the divisor 1 (2B: −2.8 [−5.8, 0.1]; record row R11); on MATH-500 under greedy
decoding 14.2 [8.8, 19.6] and 18.2 [13.8, 22.6] (2B: −4.0 [−7.6, −0.2]; record row R12). The restored runs use eager execution with a forward hook; a hook that changes nothing reproduces unhooked eager
execution token for token (checked at BaseRule's heads at 2B, 4B and 9B). The other arms ran with graph execution; the two execution modes were compared at BaseRule's heads on greedy OlympiadBench at 2B, 4B and 9B, not for the MATH-500 runs of the table above (record rows R11 and R10: the same checkpoint run eagerly differs from its compiled run by +0.7 [−2.7, 4.0], +3.9 [0.0, 8.0] and −1.5 [−4.9, 1.9] points of loop share).

### Held-out OlympiadBench (frozen protocol, 2,696 samples per arm)

| Size | Arm | Δ loop share | Δ accuracy | Δ accuracy, both forced |
|---|---|---:|---:|---:|
| 2B | Horizon-2B | −24.2 [−27.0, −21.6] | +16.0 [13.8, 18.3] | +3.1 [1.6, 4.5] |
| 2B | its matched control | +8.2 [6.3, 10.1] | −2.9 [−4.3, −1.6] | −2.6 [−4.0, −1.2] |
| 2B | BaseRule | −18.2 [−20.7, −15.7] | +14.5 [12.5, 16.6] | +4.3 [2.8, 5.7] |
| 2B | its matched control | +2.9 [1.1, 4.7] | −0.7 [−2.1, 0.6] | −0.6 [−2.0, 0.7] |
| 2B | n867-random | −21.3 [−24.3, −18.5] | −2.4 [−4.3, −0.5] | −12.7 [−14.5, −10.8] |
| 4B | BaseRule | +3.0 [1.6, 4.5] | +5.2 [3.6, 6.7] | −0.3 [−1.4, 0.9] |
| 4B | its matched control | −0.6 [−1.8, 0.5] | +1.7 [0.5, 2.9] | +0.7 [−0.5, 1.8] |
| 9B | BaseRule (4B indices) | −1.3 [−2.4, −0.3] | +4.6 [3.4, 6.0] | +0.5 [−0.7, 1.6] |
| 9B | its matched control | −1.2 [−2.3, −0.1] | +1.0 [−0.0, 2.2] | −0.6 [−1.6, 0.4] |

<p align="center">
  <img src="figures/heldout.png" width="900" alt="Held-out OlympiadBench: plain and with both arms forced">
</p>

### Forced termination at equal token cost

Tokens: mean generated tokens (thousands) of the arm and of the base, both forced at the 32,768-token limit. Matched
cost: arm minus the base forced at an earlier limit at which its mean tokens equal the arm's. Loop-triggered: arm minus
the base forced at its first detected loop. A star marks an interval beyond 0 after a Bonferroni correction over 18
statements.

| Size | Benchmark | Arm | Tokens (arm / base) | Matched cost | Loop-triggered |
|---|---|---|---:|---:|---:|
| 0.8B | MATH-500 | Horizon | 22.3 / 33.5 | +10.1 [8.1, 12.3]* | +10.1 [8.2, 12.2]* |
| 0.8B | MATH-500 | BaseRule | 24.4 / 33.5 | +6.9 [5.0, 8.8]* | +8.2 [6.3, 10.2]* |
| 2B | MATH-500 | Horizon-2B | 12.2 / 17.8 | +4.1 [2.4, 5.9]* | +2.6 [1.1, 4.3]* |
| 2B | MATH-500 | BaseRule | 13.0 / 17.8 | +3.1 [1.6, 4.8]* | +2.6 [1.1, 4.1]* |
| 4B | MATH-500, greedy | BaseRule | 11.1 / 18.4 | −2.0 [−3.8, −0.4] | −1.8 [−3.8, 0.2] |
| 9B | MATH-500, greedy | BaseRule | 7.5 / 15.4 | +0.6 [−0.6, 1.8] | +0.4 [−0.8, 1.8] |
| 2B | OlympiadBench | BaseRule | 23.2 / 27.4 | +4.8 [3.4, 6.3]* | +5.5 [4.0, 7.1]* |
| 4B | OlympiadBench | BaseRule | 15.6 / 18.2 | +1.1 [−0.1, 2.4] | −0.1 [−1.4, 1.0] |
| 9B | OlympiadBench | BaseRule | 14.7 / 17.2 | +2.3 [1.1, 3.6]* | +0.7 [−0.4, 1.9] |

### Later tests

`results/` also holds the analysis outputs of the tests run after the tables above were written: selection stability of
BaseRule over batches of loops at 0.8B, 2B, 4B and 9B, the integrity battery and milder doses, truncation against removal on
OlympiadBench, the two audit checks on labelled, public and audit-tuned edits, the 27B models, runs continued to a
limit of 65,536 tokens, the detector settings, the copy cost of random neuron-11 directions, head selection by output
zeroing, the ledger of capped runs and decoy injection (record rows R4-D, R4-E(i), R4-E(ii), R3-A, R3-F), the head rule on Olmo-Hybrid-Think-SFT-7B and the base screen of five more models, three of them also without the presence penalty (record rows OH-L, M5, M5-NP); then the restoration control on matched heads, the intervals of the 9B greedy writes, the finish-share term under attention-head removal, the escape measure of the other-neuron writes,
the token cost of loop-triggered forcing, the gate and value inputs of neuron 11 under head ablation, and BaseRule on
OlympiadBench under greedy decoding at 4B and 9B (record rows R5-A to R5-G); then, on held-out OlympiadBench, BaseRule
under greedy decoding at 2B and with the heads selected on 9B, matched token cost, a limit of 65,536 tokens and the two
intermediate decodings (R6-A to R7-C and R7-E); the capped runs without a detected loop, escape writes at 4B and 9B, truncation
against output scaling and the mild dose at 4B (R8-A to R8-D); the 0.8B editor-made edits, random same-layer head sets,
a second sampling seed and the stages of forced termination (R9-A to R9-D); the two audit checks taken apart (R10-H), the output-size restoration at 4B and 9B (R10) and the horizon dose at a fixed output size at 2B, 4B and 9B on OlympiadBench and on MATH-500 (R11, R12), and the split of the heads' readout into its constant offset and its varying content at that size (R13, not printed in the paper), and a second sampling seed of the 0.8B comparison under forced termination (R15, not printed in the paper); the two audit checks against held-out labels of 41 edits, with six more edits dosed on the checks' data (R16), and the integrity battery on the fixed-size arms at 4B and 9B (R17). The scripts of
these later tests are not in `experiments/`. [`docs/reproduction.md`](docs/reproduction.md) maps each file to its row in
[`record/experiments_record.md`](record/experiments_record.md).

## <a name="figures"></a> 🖼️ Figures

| Escape taxes copying | Specificity of BaseRule's head choice |
|---|---|
| <img src="figures/tax.png" width="420" alt="Exact copying before and after each edit"> | <img src="figures/rule_null.png" width="460" alt="BaseRule against 19 random same-layer head sets"> |

| Loop period under truncation | Transfer of the escape benefit |
|---|---|
| <img src="figures/period.png" width="420" alt="Loop period under truncation"> | <img src="figures/transfer.png" width="420" alt="Transfer tests of the escape benefit"> |

Every figure of the paper is redrawn by the scripts in [`tools/figures/`](tools/figures/) (Fig. 1, 2, 3 and 5 from values typed into the scripts, Fig. 6 and 9 are schematics, the others from `results/`):

```bash
cd tools/figures
python paper_figs.py && python paper_figs2.py && python make_teaser.py     # writes to tools/figures/out/
```

## <a name="proofs"></a> 🧮 Proofs

[`proofs/`](proofs/) holds the Rocq proofs of the statements of the paper's appendix and, for each, an independent Lean 4
cross-check with the same base name (over the rationals or, for HorizonExp and RhoTrunc, an abstract linearly ordered
field; Appendix A): HorizonEdit, HorizonExp, RhoTrunc, PeriodStep, DeltaFamiliarity, DeltaHorizon, Headroom, Ledger, SplitBias,
LoopMediation and EpsNorm.

```bash
cd proofs/lean && for f in *.lean; do lean "$f"; done
cd ../rocq && for f in *.v; do rocq compile "$f"; done
```

The theorems are exact statements about a parameterisation, an idealised recurrence or an accounting identity. They
are not evidence about the models' behaviour.

## <a name="layout"></a> 🗂️ Repository layout

| Path | Contents |
|---|---|
| `loopedits/` | loop detector, edit operations, BaseRule, decoding and forced termination, loader of the original release's grader, statistics |
| `tools/` | command-line tools: apply an edit, select heads, generate, force, analyse; figure scripts |
| `configs/` | decoding protocols, forced termination, detector settings, list of the Qwen3.5 and Gemma models (the models of the limit tests of Section 4.7 are named in record rows S27, S36, S38, M2, OH) |
| `edits/` | the manifest of edits |
| `data/` | the ids of the 512 development-set problems, in run order |
| `experiments/` | the scripts that produced part of `results/`, as run (see `docs/reproduction.md`) |
| `results/` | analysis outputs behind the paper's tables and figures |
| `record/` | the tests behind the paper's statements, and further tests, with the predictions that held and the predictions that failed |
| `proofs/` | Lean 4 and Rocq files |
| `figures/` | rendered figures |
| `tests/` | CPU tests of the detector, the edit algebra, the statistics and the forcing rules |
| `docs/` | reproduction notes |

## <a name="reproducibility"></a> ✅ Reproducibility

[`docs/reproduction.md`](docs/reproduction.md) maps every table and figure of the paper to its result file and script,
lists the steps from a base checkpoint to a table row, and states what this repository does not contain (its
Section 4): among others, model weights, edited tensors written by an editor, raw generations, the benchmark data and
grader of the original release, and the registrations and run logs of the tests.

## <a name="citation"></a> 📚 Citation

```bibtex
@misc{hong2026beyondloopescape,
  title         = {Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in {LLM} Weight-Space Editing},
  author        = {Seungki Hong and Taekwang Jang},
  year          = {2026},
  eprint        = {2612.19633},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.19633}
}
```
