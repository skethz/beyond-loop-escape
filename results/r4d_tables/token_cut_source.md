# Source of the 26 / 40 / 51 % token cuts (plain runs, MATH-500)

| size | decoding | base run | base mean | BaseRule run | BaseRule mean | change | control mean | control change |
|---|---|---|---|---|---|---|---|---|
| 2B | frozen sampling, n = 4 | s1/m500/q2b_base | 16,938.0 | x/m500/q2b_alog_rule4 | 12,498.3 | -26.2 [-28.8, -23.9] % | 16,921.9 | -0.1 [-2.0, +1.8] % |
| 4B | greedy, n = 1 | x/g/q4b_base | 17,918.2 | x/g/q4b_alog_rule4 | 10,748.0 | -40.0 [-45.7, -33.8] % | 18,136.7 | +1.2 [-5.9, +8.5] % |
| 9B | greedy, n = 1 | x/g/q9b_base | 15,102.8 | x/g/q9b_alog_rule4 | 7,393.0 | -51.0 [-55.7, -45.9] % | 13,085.6 | -13.4 [-20.5, -5.7] % |
