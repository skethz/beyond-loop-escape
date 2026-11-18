# Reproduction notes

## 1. From a base checkpoint to a table row

1. Download the public checkpoint and keep it as a directory with `model.safetensors`, tokenizer and config files.
2. Build the edited checkpoint: `tools/apply_edit.py` (CPU). Check `edit.json`: Horizon changes four entries of
   three `A_log` tensors; n11-scale changes the 1,024 entries of one column.
3. Generate under the frozen protocol or its greedy variant: `tools/generate.py` (GPU, vLLM), once for the base and
   once for each arm.
4. Apply forced termination to every run: `tools/force.py`. For the equal-cost comparison, force the base at earlier
   limits (`--cap 4096`, `8192`, `16384`) and at the first detected loop (`--at-loop`); the matched limit is computed per arm as
   in `experiments/s3f_caps.py` (the limit at which the base's mean tokens equal the arm's) and passed with `--cap`.
5. Compare: `tools/analyze.py` gives loop share, accuracy and tokens with paired problem-bootstrap intervals.
6. For BaseRule on a new model: `tools/select_heads.py` on the base model's own plain generations, then step 2 with
   the selected heads and with `--edit matched-control`.

## 2. Tables and figures of the paper

| Paper item | Result files | Script that wrote them | Figure script |
|---|---|---|---|
| Fig. 1 (overview) | values of the items below; panel 1: 7.9 and 48.1 are author-reported, 97.9 is from a summary file that is not included (Section 4) | — | `tools/figures/make_teaser.py` |
| Fig. 2 (detector, forced termination) | schematic; three accuracies from `r8_forcing.json` (0.8B MATH-500) | — | `paper_figs2.py` (`fig_measure`) |
| Table 1 (names; runs that loop and loops that end); Section 4.1, accuracy where the edit finishes and the forced base answers (`classes/*/both_fin`) | `posthoc_ci_panel.json` (`classes`) | not included | — |
| Fig. 3 (copy tax) | values entered in the script, from `t66_analysis.json`, `s6_analysis.json`, `g3_analysis.json`, `e4a_analysis.json` and `s_analysis.json` | not included | `paper_figs2.py` (`fig_tax`) |
| Fig. 4 (parts of Pub-50); Section 4.6 | `e12_analysis.json`, `e13_analysis.json`, `e14_analysis.json` | not included | `paper_figs.py` (`fig_published`) |
| Fig. 5, Table 4 (transfer of escape) | values entered in the script, from `hb_analysis.json`, `h1_analysis.json`, `r3a_ledger.json`, `fs_analysis.json`, `t83_analysis.json`, `g3_analysis.json`, `x_analysis.json`, `r8_B.json` and `t92_analysis.json` (the interval of the 2B n867-random bar) | `h1_analyze.py`, `x_analyze.py` (the others not included) | `paper_figs2.py` (`fig_transfer`) |
| Table 2 (horizon divisors at 2B) | `fp_analysis.json` (loop shares and periods), `f_analysis.json` (paired intervals of the loop-share and accuracy differences; also Section 5.3, late loss on long texts, record row F2; and Section 5.4, the four heads BaseRule selects at 0.8B and 2B, key `F3`, record row F3) | `fp_analyze.py` (first file); `f_analysis.json`: not included (the head scores behind its key `F3` are computed by `f3_rule.py`) | — |
| Fig. 6 (BaseRule) | schematic | — (the selection it depicts is computed by `f3_rule.py`) | `paper_figs.py` (`fig_method_rule_col`) |
| Section 5.2, the forced result of Horizon-2B on MATH-500 (`e3_analysis.json`; record row E2b); Fig. 7, Table 5 (BaseRule on MATH-500) and Section 5.4, Result; Section 5.4, which heads carry the effect (`e91011_analysis.json`; record rows E9, E10) | `e3_analysis.json`, `x_analysis.json`, `e467_analysis.json`, `e91011_analysis.json`, `s4g_analysis.json` (forced values at 4B and 9B; record row S4g) | `e3_analyze.py`, `e467_analyze.py`, `e91011_analyze.py`, `x_analyze.py` (`s4g_analysis.json`: not included) | `paper_figs.py` (`fig_rule_null`) |
| Fig. 8 (loop period); Section 6.1 (its printed intervals are in `posthoc_ci_mech.json`, keys `A_fp_2b_m500` and `B_r1`) | `fp_analysis.json`, `r1_period.json` | `fp_analyze.py`, `r1_period.py` | `paper_figs2.py` (`fig_period`) |
| Fig. 9 (probe design) | schematic | — | `paper_figs2.py` (`fig_probes`) |
| Fig. 13 (local probes); Sections 6.2 to 6.5 | `fp2_analysis.json`, `fp3_analysis.json`, `fp4_analysis.json`, `fp7_analysis.json` | `fp2_analyze.py`, `fp3_analyze.py`, `fp4_analyze.py`, `fp7_analyze.py` | `paper_figs2.py` (`fig_local`) |
| Fig. 10 (recurrent against attention heads); Section 6.6 (the paired differences of the attention-head arm and of GDN-head removal against BaseRule are in `posthoc_ci_equiv.json`, key `A_m500_2b`) | `hy_analysis.json` | `hy_analyze.py` | `paper_figs.py` (`fig_specific`) |
| Fig. 11, Table 6 (held-out OlympiadBench); Section 4.5, Horizon under forced termination on OlympiadBench (`e91011_analysis.json`; record row E11); Sections 4.7 and 5.2, n867-random and Horizon-2B under forced termination on OlympiadBench (`hcb_analysis.json`; record row HCB); Section 7, capped runs without a detected loop (`h1x_crosstab.json`); Section 7, BaseRule against its control at 4B and 9B (intervals in `posthoc_ci_heldout.json`, `families/*/contrasts`) | `h1_analysis.json`, `hcb_analysis.json`, `h1x_crosstab.json`, `e467_analysis.json`, `e91011_analysis.json` | `h1_analyze.py`, `hcb_analyze.py`, `h1x_crosstab.py`, `e467_analyze.py`, `e91011_analyze.py` (all but `hcb_analyze.py` import `t98_analyze.py`) | `paper_figs.py` (`fig_heldout`) |
| Fig. 12 (directions written into n11); Section 4.3 | `t52_analysis.json` | not included | `paper_figs2.py` (`fig_generic`) |
| Section 4.2, match length against layout (record row T57) | `t57_analysis.json` | not included | — |
| Section 4.2 and Fig. 1 panel 5, activation by repeat | values typed into the script; their result file is not included | not included | `make_teaser.py` |
| Sections 4.2, 4.3 and 5.2: AUC of earlier occurrences, the rank and cosine in the pre-trained checkpoint and the A_log and decay bias that later training left unchanged (record row B1), loop selectivities of layer-19 neurons, and the dead zone of the column scale (record row T5; `t68_analysis.json` repeats its values 0.012 and 0.657 as `escape_T5`) | result files not included | not included | — |
| Section 5.4, Result and Specificity (the rule selected on 9B against its matched control; comparison with the longest-horizon heads); Table 5, row for the rule selected on 9B; Section 7, the heads selected on 9B itself on OlympiadBench | `n9_analysis.json` | not included | — |
| Table 7 (decoding and selection data); Section 5.4 | `np_analysis.json`, `ds_analysis.json` | not included | — |
| Section 6.6, truncation against output scaling at 0.8B and 4B | `ts_analysis.json` | not included | — |
| Section 4.3, the 21 directions: share of looped runs that finish | `p1a_analysis.json` | not included | — |
| Section 4.4, write norms; Section 5.4, cost of one selection | `p1c_measure.json` | not included | — |
| Section 4.4 and 5.1, copying at 0.8B and the forced result of n998-rewrite | `p1b_analysis.json` | not included | — |
| Section 4.7, search for an escape site at 2B | `es_analysis.json` | not included | — |
| Section 6.5, truncation with the output size restored; normalised output size of the truncated heads (0.14, 0.13: `norm_ratio_trunc_over_base`); output scaling by 1/8 against truncation (arm iv, `diff/iv-ii`) | `p2b_analysis.json` | not included | — |
| Record row P2b-f (the same hook on the base model) | `p2bf_analysis.json` | not included | — |
| Appendix B, Minerva (record row P2a) | `p2a_analysis.json` | not included | — |
| Section 6.6, loop shares of Nemotron-3-Nano-4B and Qwen3-4B | `hy_analysis.json` | `hy_analyze.py` | — |
| Record row P2c | `p2c_analysis.json` | not included | — |
| Section 6.5, loop share against measured output size; output size of the control heads | `se_analysis.json` | not included | — |
| Section 6.6, mean ablation at 0.8B and 4B | `ma_analysis.json` | not included | — |
| Table 8 (equal token cost); Section 7 | `s3f_analysis.json` | `s3f_analyze.py` (from the limits of `s3f_caps.py` and the forced runs of `s3f_cb.py`) | — |
| Section 5.4, generation cost: mean tokens of the base and of BaseRule in plain runs at 2B and at greedy 4B and 9B (`mean_tokens` of the `plain` variants) | `s3f_analysis.json` | `s3f_analyze.py` | — |
| Section 5.4, generation cost: token changes of BaseRule and of the matched controls (26%, 40%, 51%; -13 to +1%) | `r4d_tables/token_cut_source.json` | not included | — |
| Section 5.4, generation cost: the frozen-protocol token cuts at 4B and 9B (20%, 22%) | read from the token counts of the runs; result file not included | not included | — |
| Table 3 (claims and proofs) | `proofs/` | — | — |
| Appendix B, the gain without the problems that supplied the loops (record row R4) | `r4_excl.json` | not included | — |
| Section 4.4, copy cost of the editor-made edits of Table 1 and of the parts of Pub-50 (record row S6) | `s6_analysis.json` | not included | — |
| Section 4.4, copying and likelihood cost of BaseRule at 2B, 4B and 9B (record row E4a) | `e4a_analysis.json` | not included | — |
| Section 5.1, zero-input horizons and the heads' order and horizons on real text; Appendix A.1, zero-input horizons; Section 5.3, the 2B Horizon heads' horizons on real text against the median loop period (record row E8) | `e8_analysis.json` | not included | — |
| Record row R2 | `r2_subthreshold.json` | not included | — |
| Section 7, the problem OlympiadBench shares with MATH-train (record row R7) | `r7_overlap.json` | not included | — |
| Sections 1, 3, 4.5 and 5.1 and Fig. 2, plain and forced accuracies at temperatures 0.6 and 0.9 and the shares of forced runs closed and cued (record rows R8, T60, T65) | `r8_forcing.json` | not included | — |
| Section 4.5, forced answers at loop onset against natural escapes on the development set (record row T14) | `t14_post.json` | not included | — |
| Section 6.6, output scaling against the horizon dose (record row S1o) | `s1o_analysis.json` | not included | — |
| Record row S2w | `s2w_analysis.json` | not included | — |
| Section 5.4, BaseRule under forced termination on MATH-500 at 4B and 9B (record row S4g) | `s4g_analysis.json` | not included | — |
| Section 5.3, the earlier integrity battery (record row S5c) | `s5c_analysis.json` | not included | — |
| Section 4.4, the layer-15 write's input as a loop detector (record row S7) | `s7_analysis.json` | not included | — |
| Section 7, runs continued to 65,536 tokens: 0.8B and 2B MATH-500, 4B and 9B OlympiadBench (record row CX) | `cx_analysis_stage1.json` | not included | — |
| Section 4.7, writes to a 9B neuron (record row HJ stage 2) | `hj_analysis.json` | not included | — |
| Section 4.7, four edits on bases with less headroom (record row HS) | `hs_analysis.json` | not included | — |
| Section 4.7 (record row HX) | `hx_analysis.json` | not included | — |
| Section 4.7, base screen of five more models on OlympiadBench (record row M5) | `m5_screen.json` | not included | — |
| Record row M5-NP | `m5np_screen.json` | not included | — |
| Section 4.7, a head rule on Olmo-Hybrid-Think-SFT-7B (record row OH-L) | `ohl_analysis.json` | not included | — |
| Section 5.4, specificity of the head choice: batches at 2B (record row R3-B) | `r3b_2b_analysis.json` | not included | — |
| Sections 5.3 and 9, the separate integrity battery (calibrated on the bases; not used by the checks): copying, retrieval, variable tracking (record row R3-C) | `r3c_analysis.json` | not included | — |
| Section 6.6, removal and mean subtraction at BaseRule's heads on OlympiadBench (record row R3-D) | `r3d_analysis.json` | not included | — |
| Section 9, the composite of two writes dosed on the copy probe; the two checks against the battery labels of 15 edits, which enter the pooled table of record row R16 (record row R3-E) | `r3e_analysis.json` | not included | — |
| Record row R3-E addendum | `r3e_analysis_addendum_r3d.json` | not included | — |
| Record row R3-F | `r3f_analysis.json` | not included | — |
| Section 5.3, costs and shares of the loop reduction at the divisors 32 and 256 (record row R4-B) | `r4b_battery.json`, `r4b_loops.json`, `r4b_readings.json` | not included | — |
| Section 5.4, specificity of the head choice: batches at 4B (record row R4-C 4B) | `r4c_4b_analysis.json` | not included | — |
| Section 5.4, specificity of the head choice: batches at 9B (record row R4-C 9B) | `r4c_9b_analysis.json` | not included | — |
| Section 2.3, detector settings (`r4d_detector.json`); record row R4-D | `r4d_detector.json`, `r4d_tail.json` | not included | — |
| Section 4.4, copy cost of the random directions written to neuron 11 (record row R4-E(i)) | `r4e1_analysis.json` | not included | — |
| Section 5.4, heads selected by zeroing the output instead of erasing the memory (record row R4-E(ii)) | `r4e2_analysis.json` | not included | — |
| Section 7, runs continued to 65,536 tokens: 0.8B and 2B OlympiadBench (record row R4-E(iii)) | `r4e3_analysis.json` | not included | — |
| Section 9, four of the ten edits dosed on both checks' data (record row R4-F) | `r4f_analysis.json` | not included | — |
| Section 4.7, Qwen3.6-27B (record row S36) | `s36_analysis.json` | not included | — |
| Section 4.7, further Qwen3.6-27B runs (record row S36C) | `s36c_minerva.json`, `s36c_olympiad_s1.json`, `s36cx_analysis.json`, `s36c_uuflip_olympiad_s1.json`, `s36c_uuflip_minerva.json` | not included | — |
| Section 5.4, generation cost: a repetition penalty and no-repeat 32-grams on the base (record row X1) | `x1_analysis.json` | not included | — |
| Record row X2b | `x2b_analysis.json` | not included | — |
| Section 9, public edits by other editors (record row XA) | `xa_analysis.json` | not included | — |
| Sections 4.1, 6.6 and 7: the mean error of the finish-share term, and capped runs without a detected loop after attention-head removal and at 4B and 9B on OlympiadBench (record row R3-A) | `r3a_ledger.json` | not included | — |
| Section 5.4, generation cost: the base with thinking off (record row XT) | `xt_analysis.json` | not included | — |
| Section 9, three further runs of our editor (record row AG3, editor trials) | `ag3_analysis.json` | not included | — |
| Section 6.5, restoration on truncated control heads at 2B (record row R5-A) | `r5a_analysis.json` | not included | — |
| Section 4.3, the same write through three other layer-19 neurons (record row R5-D) | `r5d_analysis.json` | not included | — |
| Table 8 caption, tokens of loop-triggered forcing relative to the arm (record row R5-E) | `r5e_tokens.json` | not included | — |
| Section 4.2, the gate and value inputs of neuron 11 under head ablation (record row R5-F) | `r5f_analysis.json` | not included | — |
| Section 7, greedy runs on OlympiadBench at 4B and 9B (record row R5-G; the 2B greedy runs are in `r6_analysis.json`) | `r5g_analysis.json` | not included | — |
| Section 7, greedy runs on OlympiadBench: controls and the heads selected on 9B, with their gain over the base (record rows R6-A, R6-B, R6-C) | `r6_analysis.json` | not included | — |
| Section 7, 2B greedy on OlympiadBench at equal token cost (record row R7-A) | `r7round_A.json`, `r7a_caps.json` | not included | — |
| Section 7, the heads selected on 9B against their matched control (record row R7-B; the runs of R6-B with the control added and a separate bootstrap) | `r7round_B.json` | not included | — |
| Section 7, greedy runs with a 65,536-token limit at 4B and 9B (record row R7-E) | `r7round_E.json` | not included | — |
| Section 7, one change of the greedy variant alone at 4B and 9B (record row R7-C) | `r7round_C.json` | not included | — |
| Section 7, the count of 18 settings of BaseRule under forced termination at 2B to 9B: frozen protocol on MATH-500, OlympiadBench and Minerva at three sizes; greedy variant on MATH-500 at 4B and 9B and on OlympiadBench at 2B, 4B and 9B; the two intermediate decodings on OlympiadBench at 4B and 9B | `r3e_analysis.json` (MATH-500, frozen), `hcb_analysis.json` (OlympiadBench, frozen), `p2a_analysis.json` (Minerva), `s4g_analysis.json` (MATH-500, greedy), `r6_analysis.json` and `r5g_analysis.json` (OlympiadBench, greedy), `r7round_C.json` (intermediate decodings) | see the rows of these files | — |
| Section 7, the 16-gram repeat measure for capped runs without a detected loop (record row R8-A) | `r8a_approx.json` | not included | — |
| Section 4.7 and Appendix B (record row R8-B) | `r8_B.json` | not included | — |
| Section 6.6, truncation against output scaling on OlympiadBench at 2B (record row R8-C) | `r8_C.json` | not included | — |
| Section 5.3, the divisor 32 on OlympiadBench at 4B, frozen protocol and greedy (record row R8-D) | `r8_D.json` | not included | — |
| Section 4.5, the 0.8B editor-made edits under forced termination on OlympiadBench (record row R9-A) | `r9_A.json` | not included | — |
| Section 7, second seed of the forced comparison at 2B (record row R9-B) | `r9_B.json` | not included | — |
| Section 5.4, BaseRule against random head sets on OlympiadBench at 4B and 9B (record row R9-C) | `r9_C.json` | not included | — |
| Section 5.1, forced termination without the boxed cue (record row R9-D) | `r9_D.json` | not included | — |
| Section 9, per-edit table of the 16 edits of R3-E and its addendum, all of which enter R16's pooled table of 41 edits (15 rows with source "registered", the edits of record rows R3-E and R10-H, and "R3-D removal" with source "addendum"; R4-F's four, also labelled before R16, are in `r4f_analysis.json`) | `r3e_edits.csv` | not included | — |
| Section 5.4, BaseRule against its matched control (paired intervals) | `audit_abstract_ci.json` | not included | — |
| Section 6.5, short-loop onset under the divisor 32 with and without the presence penalty (record row FP5) | `fp5_analysis.json` | not included | — |
| Sections 6.4 and 6.5, Copy-head attention under truncation and under the mild dose (record row FP8) | `fp8_analysis.json` | `fp8_analyze.py` | — |
| Section 4.2, rank of n11 among MLP neurons (record row G2) | `g2_analysis.json` | not included | — |
| Sections 3, 4.7 and 5.4: headroom by model size, and the 4B and 9B shares of MATH-500 samples that reach the limit (record row S1, S1x) | `s1x_analysis.json` | not included | — |
| Section 4.7, the 2B homolog column-scale series (record row S3c); Section 5.2, Horizon-2B against its matched control (record row S3b) | `s3bc_analysis.json` | not included | — |
| Table 8, matched limits (record row S3f) | `s3f_caps.json` | `s3f_caps.py` | — |
| Sections 4.7 and 5.4 and Table 4: the 4B homolog of neuron 11 (r = 0.87) and head matches between sizes (record row S4b) | `s4b_analysis.json` | not included | — |
| Sections 4.4 and 4.7, Fig. 3 and Table 4 (r = 0.93), the 2B homolog and its write; Section 5.2, same-index match of the GDN heads within their layer and the likelihood cost of Horizon-2B (record rows S2, S3) | `s_analysis.json` | not included | — |
| Sections 5.2 and 5.4, A_log correlations between sizes (record row S4a) | `s4a_analysis.json` | not included | — |
| Section 4.7, the 2B homolog's write inside loops in excess of other text, against n11's (0.41 is the ratio of the two values of S; record row T88) | `t88_analysis.json` | not included | — |
| Section 4.4, detector AUCs | `t66_posthoc_roc.json` | not included | — |
| Section 4.7, n867-random in new MATH-500 generations (loop share, accuracy change) and by base loop state (record row T92, T92-S) | `t92_analysis.json` (the runs and their differences; its arm R3 is n867-random), `t92s_analysis.json` (by base loop state) | not included | — |
| Section 7, n867-random on OlympiadBench (record row T97) | `t97_analysis.json` | not included | — |
| Section 4.7, a more loop-selective layer-12 neuron at 2B (record row T98) | `t98_analysis.json` | `t98_analyze.py` | — |
| Section 6.5, the heads' output scale on one MATH-500 problem (the check behind "lie near that scale") | `diag_s2w_eps.json` | not included | — |
| Record row R3 | `r3_detector.json` | not included | — |
| Section 3, the grader fallback (record row R6) | `r6_grader.json` | not included | — |
| Section 4.2, upstream heads of n11 (record rows T56, R5-F) | `t56_analysis.json` (the registered test of the three heads; its single-head effects are shares of the activation, 0.55 to 0.61), `r5f_analysis.json` (the single and pair removals that the paper prints, as shares of the response, and the gate-times-value reproduction) | not included | — |
| Section 5.1, dose and single heads at 0.8B; Sections 5.1 and 6.6, removal of all four heads against truncation (record row T67; the intervals of the single-head shares are in `posthoc_ci_panel.json`, key `t67`) | `t67_analysis.json` | not included | — |
| Sections 5.1 and 6.6, removal of L12H12 against truncating it at 0.8B (record row T67b) | `t67b_analysis.json` | not included | — |
| Section 4.7, writes to a 9B neuron: copy calibration (record row HJ stage 1) | `copy_choice.json` | not included | — |
| Record row M2d (i) | `m2d_ratio.json` | not included | — |
| Section 4.7, Qwen3.6-27B: registered predictions (record row S36) | `s36_pred.json` | not included | — |
| Record row CX, second stage: Qwen3.5-27B on OlympiadBench continued to 65,536 tokens (not printed in the paper) | `cx_analysis_stage2.json` | not included | — |
| Record row R10 (restoration at BaseRule's heads at 4B and 9B; its restored runs are the divisor-4096 arms of R11) | `r10_analysis.json` | not included | — |
| Section 6.5, horizon dose at a fixed output size at BaseRule's heads at 2B, 4B and 9B on OlympiadBench (record row R11) | `r11_analysis.json` | not included | — |
| Section 6.5, the same on MATH-500 (record row R12) | `r12_analysis.json` | not included | — |
| Record row R13: the readout of BaseRule's heads split into its constant offset and its varying content at a fixed output size (not printed in the paper) | `r13_analysis.json` | not included | — |
| Record row R15: second sampling seed of the 0.8B comparison under forced termination (not printed in the paper) | `r15_analysis.json` | not included | — |
| Section 9, the ten edits dosed on both checks' data (six of them here) and the two checks against the labels of 41 edits (record row R16) | `r16_analysis.json` | not included | — |
| Section 6.5, the integrity battery on the fixed-size arms at 4B (record row R17; the file also holds the 9B readings, which the paper does not print) | `r17_analysis.json` | not included | — |
| Sections 2.3, 4.1 and 5.4, tables computed on existing runs (record row R4-D) | `r4d_tables/` | not included | — |
| Section 5.1, share of BaseRule's forced advantage in runs that the base loops through and the edit finishes, and BaseRule's accuracies in those runs (`eLN`, `cb_LN`, `pLN`; record row cells-rule4) | `cells_rule4.json` | not included | — |
| Section 5.1, the same accuracies for the edit of Hu et al. | result file not included | not included | — |
| Section 5.1, accuracies in runs that the base loops through and the edit finishes (the edit's: `eLN`; the forced base's: `eLN` minus `cb_LN` of `fs4c_cells.json` over `pLN`); record row FS3b | `fs1_cells.json` | not included | — |
| Section 4.4, accuracy on runs that two edits both finish (record row FS1m) | `fs1_match.json` | not included | — |
| Section 4.1, runs that both models end unaided (record row FS1u) | `fs1u_clean.json` | not included | — |
| Section 4.1, the finish-share term on OlympiadBench (record row FS3b) | `fs3b_analysis.json` | not included | — |
| Section 5.1, the same share for Horizon (record row FS4c) | `fs4c_cells.json` | not included | — |
| Section 4.4, exact copying of 20 edits (record row FS5) | `fs5_analysis.json` | not included | — |
| Section 5.1, the forced advantage in rescued runs on OlympiadBench (record row FS6) | `fs6_analysis.json` | not included | — |
| Section 5.1, the same on Minerva (record row FS6b) | `fs6b_analysis.json` | not included | — |
| Section 7, runs that both models end unaided at 4B and 9B (record row FS7) | `fs7_cells.json` | not included | — |
| Record row FS8 (part A) | `fs8_A.json` | not included | — |
| Record row FS8 (part B) | `fs8_B.json` | not included | — |
| Section 4.1, the finish-share term and the remainder of an edit's gain (record row FS) | `fs_analysis.json` | not included | — |
| Record row FS2 (interim, FS2b complete) | `fs_analysis_fs2b_interim.json` | not included | — |
| Record row G1-gen | `g1_analysis.json` | not included | — |
| Section 4.1, the rebuilt edit of Hu et al. (record row G2b) | `g2b_analysis.json` | not included | — |
| Section 4.7 and Table 4, the write to Gemma 3 270M's detector (record row G3) | `g3_analysis.json` | not included | — |
| Section 4.7, gains against headroom over 17 settings (record row HB) | `hb_analysis.json` | not included | — |
| Record row HF | `hf_analysis.json` | not included | — |
| Section 4.7, the loop-selective 9B neuron (record row HJ stage 1) | `hj_select.json` | not included | — |
| Record row M1 | `m1_analysis.json` | not included | — |
| Record row M1 | `m1_calib.json` | not included | — |
| Section 4.7, the capped share of Falcon-H1-Tiny-R-90M (record row M1b) | `m1b_analysis.json` | not included | — |
| Section 4.7, Falcon-H1-Tiny-R-90M (record row M2) | `m2_analysis.json` | not included | — |
| Record row M2b | `m2b_analysis.json` | not included | — |
| Record row M2c (stage 1) | `m2c_stage1.json` | not included | — |
| Record row M2d (ii) | `m2d_analysis.json` | not included | — |
| Record row M5: post hoc check of the thinking-close sequence of Nemotron-Nano-9B-v2 in the same screen (not printed in the paper) | `m5_nemotron_close_posthoc.json` | not included | — |
| Record row NSb | `ns_fs6b.json` | not included | — |
| Section 4.7, Olmo-Hybrid-Think-SFT-7B base runs (record row OH) | `oh0_descriptive.json` | not included | — |
| Record row R3-B (0.8B); Section 5.4 | `r3b_08b_analysis.json` | not included | — |
| Section 7, matched limits for greedy OlympiadBench at 4B and 9B (record row R6-C; the comparison is in `r6_analysis.json`) | `r6c_caps.json` | not included | — |
| Section 4.7, Qwen3.5-27B (record row S27) | `s27_analysis.json` | not included | — |
| Section 4.7, Qwen3.8-27B base runs (record row S38) | `s38_desc.json` | not included | — |
| Section 4.4, the copying probe; Table 4, the 0.8B tax (record row T66) | `t66_analysis.json` | not included | — |
| Section 4.4, the copying tax against the scale of the write (record row T68) | `t68_analysis.json` | not included | — |
| Section 4.3, neuron 11's write inside loops (record row T72) | `t72_analysis.json` | not included | — |
| Section 4.7 and Table 4, the 2B homolog on MATH-500 (record row T83) | `t83_analysis.json` | not included | — |
| Record row X2-lite | `x2_stability.json` | not included | — |
| Section 6.5, mean subtraction (record row X3) | `x3_analysis.json` | not included | — |
| Section 9, the first two checks on 24 edits and their GPU time (record row X4) | `x4_audit.json` | not included | — |
| Record row X6 | `x6_onset_exit.json` | not included | — |
| Section 4.7 and Table 4, the 4B homolog write (record row X; the rule across sizes is in the row of Table 5) | `x_analysis.json` | `x_analyze.py` | — |
| Intervals added after the first analysis for statements of Sections 4 to 7 | `posthoc_ci_equiv.json`, `posthoc_ci_heldout.json`, `posthoc_ci_mech.json`, `posthoc_ci_panel.json` | not included | — |

Arm names inside the JSON files are run names: `rule4` BaseRule, `rulectl4` its matched control, `sp4` Horizon-2B,
`ctl4` its matched control, `sp_p50` Horizon, `sp_p25` n11-scale, `def_plain_p10` n11-rewrite, `fp32_p50` n998-rewrite, `author_p10c`, `author_p25c`, `author_p50c` Pub-10, Pub-25, Pub-50, `glm_p10` GLM, `hu_math` the edit of Hu et al., `R3` n867-random, `cb` or `d_cb` forced termination,
`k32`, `k256` the divisors 32 and 256; `rule9` the rule selected on the 9B base, `ctl9` its matched control,
`idx4` the 4B indices at 9B, `long4` the four longest-horizon heads; `np_*`, `fz_*`, `g_*` the runs without the
presence penalty, under the frozen protocol and greedy; `ds` the rule chosen from OlympiadBench loops, `math` the rule
chosen from MATH-500 loops; `g075` … `g0` output scaling by 0.75 … 0.

Rows that start with "Record row" name the test in `record/experiments_record.md` whose analysis wrote the file; that row
states the question and the outcome and, in most rows, the samples. Paths inside the result files are relative to the run directory.

`record/experiments_record.md` lists the tests behind the paper's statements, and further tests that the paper does not print, with the predictions that held and the predictions that failed; its header states the scope.

## 3. What was checked for this repository

- `tests/`: 15 CPU tests pass (detector, edit algebra on synthetic tensors, statistics, forcing rules).
- `tools/apply_edit.py`: run end to end on a synthetic checkpoint for every operation.
- `tools/figures/`: three scripts that redraw every figure (Fig. 1, 2, 3 and 5 from values typed into the scripts, Fig. 6 and 9 are schematics, the others from `results/`).
- `proofs/`: all 11 Lean files check with the toolchain in `lean-toolchain`; all 11 Rocq files compile with Rocq 9.3.0.
- `tools/generate.py`, `tools/force.py`, `tools/select_heads.py` and `loopedits/rule.py` are rewrites of the scripts in
  `experiments/` with explicit paths. They were not run on a GPU in this form. The numbers of the paper that have a script
  (see the table above) come from the scripts in `experiments/`.
- `loopedits/stats.py` draws its bootstrap resamples in one array. The scripts in `experiments/` draw theirs in one
  array or in a loop (`e3_analyze.py` does both, for different comparisons), each with its own seed, so an interval
  recomputed with `loopedits/stats.py` agrees in distribution, not necessarily digit for digit.

## 4. Not included

- Model weights, edited checkpoints and the tensors written by an editor (n11-rewrite, n998-rewrite, GLM, and the
  editor's own tensor of n11-scale, for which `edits/manifest.json` builds the scaling by -12). The edits of the
  original release (Pub-10, Pub-25, Pub-50) are part of that release; the files of the public edits by other editors
  (record row XA) are not redistributed.
- Raw generations (token ids and text) of the runs; they are several gigabytes per model.
- The benchmark data (MATH-500, OlympiadBench, Minerva, the practice problems; also AMC23, which `cb3.py` and
  `s3f_cb.py` load although the paper reports no result on it) and the grader `mathqa.py` of the original
  release. `tools/generate.py` and `tools/force.py` take their paths.
- The script that selected the development set (pseudo-randomly, by a hash of the problem). The selected ids are in
  `data/development_set.json`, in the order of the runs, with the md5 of the two practice files they index.
- The synthetic copying items, the long-context tests and the scripts of the probes on Gemma.
- Hub revisions and file hashes of the checkpoints, and pinned package versions.
- The cluster's GPU launcher that several scripts in `experiments/` require at start.
- The registrations and run logs of the tests, from which the record takes the set-up counts and settings it quotes.
- The greedy generation script `x_gen.py`, one GPU model loader and the module `qwen_math_evaluate.py` that
  `math500.py`, `mathset.py` and `common.py` import (ours: it holds the frozen protocol's sampling settings and loads
  `mathqa.py`; `tools/generate.py` applies the same protocol through `loopedits/decoding.py` (`configs/frozen.json` lists the settings); see `experiments/README.md`);
  the scripts and the result files of the rows of Section 2 whose third or second cell says so (among the scripts, those of the later
  tests listed in the README); the proof files of the four-cell split of FS1 (record row FS3b; the finish-share
  identity itself is proved in `proofs/`, file LoopMediation); and the summary file of the editor model's own MATH-500
  accuracy in Fig. 1 (`tools/figures/make_teaser.py`).
- Inputs that included scripts read and that no included script writes, other than weights, data and raw generations:
  the attention sums `attn.npz` read by `fp8_analyze.py` (written by `fp8_attn.py`), the list of the copy heads in
  `runs/fp7/rule/run.json` and the build of the checkpoints without those heads (`fp7_analyze.py`, `fp8_analyze.py`),
  and the arm list `jobs/e3_arms.json` read by `e3_arm.py`; and the forcing scripts `cb.py`, `cb2.py` and `cbg.py`
  that docstrings name (`cb3.py`, which is included, keeps the stages, texts and limits of `cb.py` and extends `cb2.py`;
  `cbg.py` is the variant for greedy runs). Docstrings and the record also name the generation scripts `gen.py`
  (development set) and `nr_gen.py` (generation with the restore hook) and the probes `t89_probe.py` and `t98_probe.py`;
  none of them is included.
