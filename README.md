# Beyond Loop Escape: artifact

Anonymous artifact for the submission "Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature
Hijacking in LLM Weight-Space Editing".

## Contents

| Folder | What it holds |
|---|---|
| `proofs/lean`, `proofs/rocq` | The machine-checked statements of Appendix A, each as a Lean 4 file and a Rocq file (same base name as in the paper's table of claims) |
| `results` | Analysis outputs behind the figures and tables: estimates, bootstrap intervals and run checks, as JSON |
| `figures` | Scripts that draw the paper's figures from `results` |
| `record` | The list of tests with the predictions that held and the predictions that failed |

## Proofs

- Lean 4: toolchain in `proofs/lean/lean-toolchain`, core library only. Check one file with `lean <File>.lean`.
- Rocq: the Rocq Prover 9.3.0, Stdlib only. Check one file with `rocq compile <File>.v`.

The theorems are exact statements about a parameterisation, an idealised recurrence or an accounting identity. They
are not evidence about the models' behaviour.

## Figures

Python 3 with matplotlib. From `figures/`: `python3 paper_figs.py`, `python3 paper_figs2.py`, `python3 make_teaser.py`.
The scripts read `results/*.json`; a few values are entered in the scripts with the section that reports them.
`figures/fonts` holds Inconsolata (SIL Open Font License) converted to TrueType outlines for embedding.

## Not included

Model checkpoints, edited weights and raw generations are not in this repository because of their size. The arm names
inside the JSON files are the run names (for example `rule4` is BaseRule, `sp4` is Horizon-2B, `sp_p50` is Horizon,
`R3` is n867-random, `cb` is forced termination).
