# Record of predictions and outcomes

Each test's hypotheses, predictions, samples, seeds and analysis were fixed before it was run. Section numbers refer to the paper.

Each row: experiment ID, question, predictions that held, predictions that failed, paper section that uses the result.
Labels in quotes are the registered outcome labels.

## Registered experiments on loop escape (Qwen3.5-0.8B unless noted).

| ID | question | holds | fails | § |
|---|---|---|---|---|
| T5 | dose series at n11 | D1, D3 | D2, D4 | §4.3 |
| T49 | random directions, direct path | — | P49a, b | §4.3 |
| T50 | random directions on the panel | P50a–f | — | §4.3 |
| T51-B | gate selectivity | P51e–h | — | §4.3 |
| T52 | 33 directions at n11 | P52f, h | 7 others | §4.3 |
| T53 | cost of unseen directions | P53a, d | P53b, c | §4.3 |
| T54 | n11 as repeat detector | P54a–e | — | §4.2 |
| T56 | conjunction of upstream heads | P56b, c, e | P56a, d | §4.2 |
| T57 | match length vs layout | a, b, c, h | d, e, f, g | §4.2 |
| T14 | quality of natural escapes | degraded escape | A1 as stated | §4.5 |
| T60 | residual over forcing (MATH-500) | P60a–e | — | §4.5 |
| T65 | temperature substitution | P65a | P65b, c | §4.5 |
| T66 | copy tax | P66a–f | — | §4.4 |
| T68 | tax threshold law | P68b, c | P68a | §4.4 |
| S2, S3 | 2B homolog and transfer | all | — | §4.7 |
| S3c | 2B homolog dose series | "no escape" | — | §4.7 |
| T83 | 2B homolog, MATH-500 (new runs) | P2, P3 | P1 | §4.7 |
| T88 | relative loop-excess write | P1, P3 | P2 | §4.7 |
| T92, T92-S | R3 on MATH-500 (new runs) | all | — | §4.7 |
| T98 | more selective 2B neuron | P1 | P2–P4 | §4.7 |
| S4b | 4B functional homologs | P1–P4 | — | §4.7 |
| G1 | Gemma headroom (exploratory) | P1–P5 | — | §4.7 |
| G3 | Gemma detector write | P1, P2 | — | §4.7 |
| G4 | Gemma tax gating | — | P1, P2 | §4.7 |
| S1, S1x | headroom by size | S1-P1, P2; S1x-P1 | S1x-P2 | §4.7 |
| T97 | R3 on OlympiadBench | P2, P3 | P1 (P4 split) | §7 |
| E12 | published edit split by write | — | composite | §4.6 |
| E13 | site or direction at layer 15 | — | site, direction ("mixed") | §4.6 |
| E14 | layer-15 components and size ("together", "neither", "direction") | — | — | §4.6 |
| S6 | copy tax of every edit | P2 (two-sided) | P1 | §4.4 |
| S7 | layer-15 read ("detector", "not distinguishable from n11") | — | — | §4.4 |

31 experiments.

## Registered experiments on horizon truncation (Qwen3.5-2B unless noted).

| ID | question | holds | fails | § |
|---|---|---|---|---|
| T67 | 0.8B dose and single heads | P67a, c | P67d (P67b "mixed") | §5.1 |
| T67b | 0.8B memory vs output | P67f | P67e | §5.1 |
| B1 | timescales set in pre-training | P1–P3 | — | §5.2 |
| S3b | sp4 on 2B MATH-500 | P1–P3 | — | §5.2 |
| S4a | parameter lineages | P1, P2 | — | §5.4 |
| F1 | dose and lengthening | P2 | P1, P3, P4 | §5.3 |
| F2 | long-range loss cost | — | P1–P4 | §5.3 |
| F3 | base-only rule recovers sp heads | — | P1–P3 ("partial") | §5.4 |
| X | rule across 2B, 4B, 9B | P0–P4, P2b | — | §5.4 |
| FP | loop period vs dose | P2, P4 | P1 (reversed), P3 | §6.1 |
| FP2 | entry and maintenance | P1–P3 | — | §6.2 |
| FP3 | self-reinforcement | P1, P3, P4 | P2 | §6.3 |
| FP4 | loop formation | P2, P3 | P1 | §6.2 |
| FP5 | presence penalty | P1 | — | §6.6 |
| FP6 | baseline repetitiveness | — | P1–P4 | §6.6 |
| FP7 | attention copy heads | P3, P4 | P1, P2 | §6.4 |
| FP8 | copy-head attention under sp4 | P2, P3 | P1 | §6.4 |
| H1 | held-out OlympiadBench | P2–P4 | P1 | §7 |
| HCB | held-out arms vs forced termination | P1–P3 | — | §7 |
| E3 | rule vs 19 random same-layer head sets | P1, P2 | — | §5.4 |
| R1 | rule heads period-selective at 2B, 4B, 9B | P1 | — | §6.1 |
| E4a | copy tax of the rule at 2B, 4B, 9B | P1, P2 | — | §4.4 |
| R2 | R3 removes repeats, not only loops | P1, P2 | — | §7 |
| R7 | OlympiadBench overlap with development data | P1 | — | §7 |
| R4 | 2B rule without the problems it saw | P1 | — | §5.4 |
| R6 | gains under strict grading | P1 | — | §3 |
| R3 | detector sensitivity (six settings) | P1 | P2 | §7 |
| R8 | CB application rates (descriptive) | — | — | §3 |
| E4c | rule cost at 4B, 9B (frozen protocol) | P1 | — | §5.4 |
| E6 | 2B held-out control arms | P1–P3 | — | §7 |
| E7 | rule in the original 0.8B | P1, P2 | — | §5.4 |
| E8 | horizons on real text | P2, P3 | P1 | §5.1 |
| HY | recurrence controls (A2 two-sided: removal suffices; B1, C1 untestable) | A1 | — | §6.7 |
| S4g | 4B, 9B MATH-500 under forcing ("below", "within"; not specific) | — | — | §5.4 |
| S2w | memory size vs content ("size"; half a period suffices) | — | — | §6.5 |
| S1o | output scaling vs horizon dose ("graded", "differs") | — | — | §6.7 |
| S5c | recall and variable tracking (rule: no "cost"; recall at ceiling from 2B) | — | — | §5.3 |
| S3f | arm under forcing vs forcing the base earlier at matched token cost, M, and vs loop-triggered forcing, D (M "beyond", Bonferroni, at 0.8B rule and sp_p50, 2B rule and sp4 on MATH-500, 2B and 9B rule on OlympiadBench; "not distinguishable" at 4B OlympiadBench and 9B MATH-500 greedy; "below" at 4B MATH-500 greedy, not Bonferroni-robust; results/s3f_analysis.json 6f836c14, 2026-11-11T22:48Z) | — | — | Table 8 |
| NP | greedy gain split into presence penalty and temperature at 4B, 9B (NP-L "both" at both sizes, Bonferroni too: E_pp +4.4 / +5.9 pp, E_T +9.0 / +7.1 pp; results/np_analysis.json 0ae13d21, 2026-11-12T01:59Z) | P1–P3 | — | Table 7 |
| DS | BaseRule chosen from OlympiadBench loops, evaluated on MATH-500 at 2B (frozen) and 4B (greedy) (DS-L "smaller gain" at both: 1 of 4 heads shared; ds − base +9.4 / +7.8 pp; ds − math −5.0 / −6.0 pp; results/ds_analysis.json c89e534d, 2026-11-12T02:02Z) | P2, P4 (95% only) | P1, P3 | Table 7 |
| N9 | BaseRule applied to the 9B base, vs matched control and long4 (rule9 = 3 of 4 4B indices + L10H16; greedy +15.8, OlympiadBench +3.3, vs long4 +6.4 / +2.5, 4B OlympiadBench vs long4 +3.4, all Bonferroni; forced: no 9B arm differs from the forced base; results/n9_analysis.json 32db0968, 2026-11-12T02:41Z) | P1a, P1b, P2–P7 | — | §5.4 |
| TS | truncation vs output scaling at 0.8B and 4B (RG "graded" at both; H "differs" at 0.8B, output gains less accuracy at matched loops: ÷32 −4.2 Bonferroni, ÷4096 −2.4; "not distinguished" at 4B; results/ts_analysis.json 4580b816, 2026-11-12T02:45Z) | RG (both), H 4B as expected | — | §6.7 |
| P1a | conditional escape of the 21 n11 directions on the development panel ("all escape": every direction raises the share of looped runs that finish, +23.9 to +88.2 pp vs base 1.3%, Bonferroni; loop share not distinguishable from base in 9 of 21; results/p1a_analysis.json fb5ea7b7, 2026-11-12T03:25Z) | readings only (no prediction) | — | §4.3 |
| P1c | BaseRule selection cost (2B 4,624 forward passes, 29 M tokens, 577 s on one B200; 9B 12,304, 73 M, 3,085 s) and the §4.4 norm convention (2.2 vs 3.6 are norms of the change; edited columns 2.0 vs 3.3); results/p1c_measure.json be07eb6e, 2026-11-12T03:26Z | measurement | — | §4.4, §5.4 |
| MA | TS addendum, mean ablation of the heads' output at 0.8B (sp_p50 heads, frozen) and 4B (BaseRule heads, greedy) ("constant part matters" at both; 0.8B mean −6.7 pp loops vs removal −46.2, truncation −38.4; 4B mean −14.4 vs removal −21.6, equal accuracy gain +13.2; all Bonferroni; results/ma_analysis.json d4c8a041, 2026-11-12T03:34Z) | MA-P1–P3 (both sizes) | — | §6.7 |
| ES | causal search over all 2B MLP gates for the best escape site (teacher-forced closing at loop onsets) ("no escape": pick L12n740, not n867 (rank 7 of 33); held-out Q vs n867 +0.83 [−0.51, +2.18]; in generation loops +31.9 pp, acc −27.9, forced −19.1, exact copy 0%; results/es_analysis.json 978ec142, 2026-11-12T03:45Z) | P3, P4, P5 | P1, P2 | §4.7 |
| P1b | copy probe and forcing at 0.8B (copy: BaseRule "no detectable cost" exact +3.5 [0.0, 6.9] pp, matched control "cost" exact −2.8 [−5.6, −0.7], n998-rewrite "no detectable cost"; forcing: n998-rewrite on MATH-500 loops −36.8, acc +34.4, forced acc 55.4 → 61.6% "above" +6.2 [4.2, 8.4]; results/p1b_analysis.json 4f7b8d6f, 2026-11-12T05:09Z) | BaseRule no cost | control no cost; n998 forced not distinguishable | §4.4, §5.1 |
| P2b | norm-restored truncation in generation, sp_p50 heads at 0.8B and 2B ("output size" for loops and accuracy at both: R_L 1.10 [1.05, 1.14] and 2.83 [2.47, 3.31]; restored arm overshoots the base at 2B, L 0.302 → 0.595, acc 67.3 → 41.1%; a ×0.125 output gain matches truncation within ~2 pp; results/p2b_analysis.json 9a99988d, 2026-11-12T05:09Z) | 0.8B loops "output size" | — | §6.5 |
| P2b-f | constant-size control for P2b's overshoot: P2b's restore hook on the base checkpoints at 0.8B and 2B ("truncated content" at both: flattening adds no loops, −0.05 [−1.4, 1.35] and −2.3 [−4.15, −0.35] pp; restored − flattened L +3.7 and +31.6 pp; results/p2bf_analysis.json 35b421f1, paths made relative, 2026-11-12T12:05Z) | 2B truncated content | — | §6.5 |
| P2c | do other 4B reasoning models loop? Nemotron-3-Nano-4B and Qwen3-4B base on OlympiadBench (frozen) and MATH-500 without the penalty ("floor" for both: L 0.9%/0.2% and 3.2%/1.7%, against Qwen3.5-4B 6.7%/23.0%; step 2 not run; results/p2c_analysis.json f34f9cc9, 2026-11-12T12:05Z) | Nemotron floor | — | §9 |
| P2a | BaseRule over five disjoint calibration batches (2B "unstable": batches without L12H12 harm, −5.8 and −6.3 pp, those with it gain +12.8 to +14.3; 4B "gain kept, size varies": 4 of 5 batches give the paper's set, b5 +9.4 more) and on fresh Minerva problems (2B "beyond its control" +7.4 vs base, +6.8 vs control; 4B, 9B "no gain"; forced not distinguishable at all sizes); results/p2a_analysis.json 25d66b69, 2026-11-12T12:05Z | B (all sizes) | A at 2B | §5.4, §7, App. B |
| SE | state-energy test of the delta rule's closed form, S1–S5, teacher-forced at the Horizon heads (0.8B, 2B): S1 "correlated" (cross term X is 6–60× the independent write W at the Horizon heads; reinforces in loops); S2 "fails" (Spearman 0.67/0.65; with measured X "predicts", an identity); S3 "order only" (measured size falls 4–100× faster than R(c)); ceiling holds at 3 of 4 heads; S4a 0.8B "fails", 2B "partly"; S4b measured size orders loop share (ρ 0.98/0.94); S5 "size drops without benefit"; results/se_analysis.json 6cb9b994, 2026-11-12T17:40Z | S2 fails, S3 order only | — | §6.5 |

52 experiments.
