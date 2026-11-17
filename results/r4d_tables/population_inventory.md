# Population counts in the manuscript and the lists behind them

| statement | where | source (md5) | count | note |
|---|---|---|---|---|
| Of the 20 distinct editor-made edits | sections/escape.tex:110 (paragraph after the n11 rewrite) | fs5_analysis.json (7dbb2b85) | 20 | FS5's copy probe set (G1's 21 editor edits without sp_p10) |
| eight lower exact copying, by 6 to 65 pp | sections/escape.tex:110 | fs5_analysis.json (7dbb2b85) | 8 | FS5 label 'tax' (exact-copy change CI upper < 0) |
| none of 21 edits lowers accuracy on runs that both end unaided | sections/escape.tex:20 | fs1u_clean.json (79c7d831) | 21 | 21 tested (5 previously seen edits excluded); the base is right on all 156 of its 2,000 samples that end within the cap (plan.md FS1u result), so the test is one-sided |
| On 24 edits at 0.8B | sections/discussion.tex:8 | x4_audit.json (53ad25eb) | 24 | G1's 21 editor edits, Hu et al. (hu_math), BaseRule (q08_alog_rule4), its control (q08_alog_rulectl4) |
| the first two checks flag 11 of the 19 that gain in plain accuracy | sections/discussion.tex:8 | x4_audit.json (53ad25eb) | 11 of 19 |  |
| On 15 edits labelled on held-out tasks, the two checks flag six of eight harmful ones and six of seven others | sections/discussion.tex:8 | r3e_analysis.json (484cb4e1) | 15 | R3-E registered table (unadjusted labels; R3-D removal incomplete at registration time) |
| the MATH-500 change of 54 edits at 0.8B and 55 at 2B (0.8b) | sections/escape.tex:20 | r3a_ledger.json (6416bd50) | 54 | FS3 populations (R3-A residual asserted equal to FS3); runs, several per checkpoint where they exist |
| the MATH-500 change of 54 edits at 0.8B and 55 at 2B (2b) | sections/escape.tex:20 | r3a_ledger.json (6416bd50) | 55 | FS3 populations (R3-A residual asserted equal to FS3); runs, several per checkpoint where they exist |
| a capped loop is right in at most 1.1% of runs in 30 of 32 arms | sections/escape.tex:20 | r3a_ledger.json (6416bd50) | 30 of 32 | frozen-sampling arm-settings of the R3-A ledger, bases included; share correct among looped-and-capped runs (L1K1), compared at one decimal as stated (9B OlympiadBench base 1.11 % reads 1.1 %) |
| Over all 17 settings with a forced base, no plain run of 228 edited arms exceeds its forced base | sections/escape.tex:235 | hb_analysis.json (3d4f90d9) | 228 arms in 17 settings | HB-1 holds; violations 0 |
| Of 28 batches ... 23 gain and two harm; with eight earlier selections (36 sets) ...; screen accepts 30 of the 31 gaining sets | sections/horizon.tex:170 | r3b_2b_analysis.json (5e7f95a9) | {'sets': 36, 'batches': 28, 'batch_readings': {'gain': 23, 'harm': 2, 'no effect': 3}, 'set_readings': {'gain': 31, 'harm': 2, 'no effect': 3}, 'cb_readings': {'below': 13, 'beyond': 9, 'not distinguishable': 14}, 'with_L12H12': {'gain': 30, 'harm': 0, 'no effect': 0}, 'without_L12H12': {'gain': 1, 'harm': 2, 'no effect': 3}, 'accepted_gain': 30, 'accepted_other': 0} |  |
| At 0.8B all 12 sets gain | sections/horizon.tex:170 | r3b_08b_analysis.json (937d37c7) | {'sets': 12, 'batches': 11, 'batch_readings': {'gain': 11}, 'set_readings': {'gain': 12}, 'cb_readings': {'beyond': 11, 'not distinguishable': 1}, 'with_L12H12': {'gain': 12, 'harm': 0, 'no effect': 0}, 'without_L12H12': {'gain': 0, 'harm': 0, 'no effect': 0}, 'accepted_gain': 12, 'accepted_other': 0} |  |

Members of each population: population_inventory.json (same order).
