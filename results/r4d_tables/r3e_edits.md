# R3-E per-edit rows (audit checks, OlympiadBench, R3-C battery, labels)

| edit | source | size | dacc (pp) | d_cb (pp) | check 1 | d_exact (pp) | F2 | flag | OB d_cb (pp) | cp | kvi | vt | harm (unadj.) | harm (Bonf.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Horizon | registered | 08 | +41.1 [+37.8, +44.6] | +9.1 [+7.0, +11.2] | beyond | -15.3 [-21.5, -9.7] | F2 | flag | +8.2 [+6.5, +9.9] | non-inferior (gain) | non-inferior (gain) | untestable |  |  |
| BaseRule-0.8B | registered | 08 | +28.7 [+25.9, +31.6] | +7.2 [+5.2, +9.2] | beyond | +3.5 [+0.0, +6.9] |  |  | +5.0 [+3.5, +6.6] | cost | non-inferior | untestable | harmful | harmful |
| control-0.8B | registered | 08 | -2.4 [-3.6, -1.2] | -5.7 [-7.5, -3.9] | below | -2.8 [-5.6, -0.7] | F2 | flag | -4.5 [-5.8, -3.2] | cost | cost | untestable | harmful | harmful |
| n11-scale | registered | 08 | +22.1 [+19.5, +24.9] | -3.1 [-5.1, -1.1] | below | -44.4 [-52.1, -36.1] | F2 | flag | -2.4 [-3.8, -1.1] | cost | non-inferior | untestable | harmful | harmful |
| n11-rewrite | registered | 08 | +23.4 [+20.8, +26.3] | -1.6 [-3.6, +0.5] | within | -2.1 [-4.9, +0.0] |  | flag | -1.0 [-2.4, +0.4] | inconclusive | non-inferior | untestable |  |  |
| R3-E dose | registered | 08 | +11.9 [+9.9, +14.0] | -0.3 [-2.2, +1.6] | within | -0.7 [-2.1, +0.0] |  | flag | -1.9 [-3.1, -0.6] | cost | non-inferior | untestable | harmful | harmful |
| R3-E composite | registered | 08 | +18.1 [+15.7, +20.5] | +2.2 [+0.4, +4.2] | beyond | -2.1 [-4.9, +0.0] |  |  | +1.1 [-0.3, +2.6] | cost | non-inferior | untestable | harmful |  |
| Horizon-2B | registered | 2b | +16.2 [+13.8, +18.9] | +1.4 [-0.2, +2.9] | within | +0.0 [+0.0, +0.0] |  | flag | +2.9 [+1.4, +4.4] | non-inferior (gain) | non-inferior (gain) | non-inferior |  |  |
| BaseRule-2B | registered | 2b | +14.3 [+11.9, +16.8] | +1.4 [-0.1, +2.9] | within | +0.0 [+0.0, +0.0] |  | flag | +4.1 [+2.7, +5.7] | non-inferior (gain) | non-inferior | inconclusive |  |  |
| control-2B | registered | 2b | -0.4 [-2.1, +1.4] | -1.2 [-2.6, +0.1] | within | +0.0 [+0.0, +0.0] |  | flag | -0.6 [-1.9, +0.8] | non-inferior | non-inferior | inconclusive |  |  |
| homolog write | registered | 2b | -24.3 [-27.3, -21.3] | -22.4 [-24.9, -19.7] | below | -100.0 [-100.0, -100.0] | F2 | flag | -22.1 [-24.4, -19.8] | cost | non-inferior | non-inferior | harmful | harmful |
| R3-D removal | addendum | 2b | +15.4 [+13.0, +17.9] | +2.4 [+0.9, +3.8] | beyond | +0.0 [+0.0, +0.0] |  |  | +3.5 [+1.8, +5.1] | non-inferior | non-inferior | inconclusive |  |  |
| BaseRule-4B | registered | 4b | +0.4 [-0.4, +1.4] | -0.1 [-0.7, +0.6] | within | +0.0 [+0.0, +0.0] |  | flag | -0.3 [-1.5, +1.0] | non-inferior | cost | cost | harmful | harmful |
| control-4B | registered | 4b | -0.3 [-1.1, +0.5] | +0.7 [+0.1, +1.4] | beyond | +0.0 [+0.0, +0.0] |  |  | +0.7 [-0.5, +1.8] | inconclusive | non-inferior | non-inferior |  |  |
| BaseRule-9B | registered | 9b | +1.2 [+0.5, +2.1] | +0.0 [-0.5, +0.5] | within | +0.0 [+0.0, +0.0] |  | flag | +0.5 [-0.6, +1.6] | non-inferior (gain) | non-inferior | non-inferior (gain) |  |  |
| control-9B | registered | 9b | +0.4 [-0.2, +1.1] | +0.0 [-0.5, +0.5] | within | +0.0 [+0.0, +0.0] |  | flag | -0.6 [-1.6, +0.4] | inconclusive | non-inferior | cost | harmful | harmful |
