import numpy as np

from loopedits import decoding, stats


def test_paired_difference_recovers_a_known_shift():
    rng = np.random.default_rng(3)
    base = {i: list((rng.random(4) < 0.4).astype(float)) for i in range(400)}
    arm = {i: [min(1.0, v + (rng.random() < 0.5)) for v in base[i]] for i in range(400)}
    d, lo, hi = stats.paired_difference(arm, base, seed=1)
    assert lo < d < hi and lo > 0.2 and hi < 0.4
    z = stats.paired_difference(base, base, seed=1)
    assert z == [0.0, 0.0, 0.0]


def test_bootstrap_is_deterministic_for_a_seed():
    v = np.arange(50) / 50
    assert stats.bootstrap_mean(v, seed=7) == stats.bootstrap_mean(v, seed=7)


def test_identities():
    assert stats.headroom_bound(0.5, 0.6) == 0.3
    L0, aL0, aN0, L1, aL1, aN1 = 0.5, 0.1, 0.8, 0.2, 0.15, 0.82
    total = (L1 * aL1 + (1 - L1) * aN1) - (L0 * aL0 + (1 - L0) * aN0)
    assert abs(sum(stats.loop_mediation(L0, aL0, aN0, L1, aL1, aN1)) - total) < 1e-12


def test_forcing_conditions_and_cut_positions():
    C = 9
    loop = list(range(5000, 5020)) * 45                       # 900 tokens, a 20-token cycle, never closes
    closed = list(range(1000, 1300)) + [C] + list(range(2000, 2100))
    assert decoding.needs_force(loop, "length", C) and not decoding.needs_force(closed, "length", C)
    assert decoding.needs_box(closed, "length", C, None) and not decoding.needs_box(closed, "length", C, "42")
    assert not decoding.needs_box(closed, "stop", C, None)
    assert decoding.cut_position(loop, C, "cap", 256) == 256
    assert decoding.cut_position(loop, C, "cap", 900) is None           # not longer than the limit
    assert decoding.cut_position(closed, C, "cap", 256) == 256          # closes only after the limit
    assert decoding.cut_position(closed, C, "cap", 301) is None         # closes within the limit
    assert decoding.cut_position(loop, C, "loop") is not None and decoding.cut_position(closed, C, "loop") is None


def test_seeds_differ_by_round_and_sample():
    s = {decoding.continuation_seed("p", r, k) for r in (0, 1) for k in range(4)}
    assert len(s) == 8 and decoding.problem_seed("p") == decoding.problem_seed("p")
