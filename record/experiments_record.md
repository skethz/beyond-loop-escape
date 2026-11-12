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
| S3f | arm under forcing vs forcing the base earlier at matched token cost, M, and vs loop-triggered forcing, D (M "beyond", Bonferroni, at 0.8B rule and sp_p50, 2B rule and sp4 on MATH-500, 2B and 9B rule on OlympiadBench; "not distinguishable" at 4B OlympiadBench and 9B MATH-500 greedy; "below" at 4B MATH-500 greedy, not Bonferroni-robust; results/s3f_analysis.json 6f836c14, 2026-11-11T22:48Z) | — | — | not yet in the paper |
| NP | greedy gain split into presence penalty and temperature at 4B, 9B (NP-L "both" at both sizes, Bonferroni too: E_pp +4.4 / +5.9 pp, E_T +9.0 / +7.1 pp; results/np_analysis.json 0ae13d21, 2026-11-12T01:59Z) | P1–P3 | — | not yet in the paper |
| DS | BaseRule chosen from OlympiadBench loops, evaluated on MATH-500 at 2B (frozen) and 4B (greedy) (DS-L "smaller gain" at both: 1 of 4 heads shared; ds − base +9.4 / +7.8 pp; ds − math −5.0 / −6.0 pp; results/ds_analysis.json c89e534d, 2026-11-12T02:02Z) | P2, P4 (95% only) | P1, P3 | not yet in the paper |
| N9 | BaseRule applied to the 9B base, vs matched control and long4 (rule9 = 3 of 4 4B indices + L10H16; greedy +15.8, OlympiadBench +3.3, vs long4 +6.4 / +2.5, 4B OlympiadBench vs long4 +3.4, all Bonferroni; forced: no 9B arm differs from the forced base; results/n9_analysis.json 32db0968, 2026-11-12T02:41Z) | P1a, P1b, P2–P7 | — | not yet in the paper |
| TS | truncation vs output scaling at 0.8B and 4B (RG "graded" at both; H "differs" at 0.8B, output gains less accuracy at matched loops: ÷32 −4.2 Bonferroni, ÷4096 −2.4; "not distinguished" at 4B; results/ts_analysis.json 4580b816, 2026-11-12T02:45Z) | RG (both), H 4B as expected | — | not yet in the paper |

42 experiments.
