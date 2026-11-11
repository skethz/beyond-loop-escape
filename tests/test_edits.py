import math

import torch

from loopedits import edits as E


def toy(n_layers=3, n_heads=4, width=8, d_mlp=6, d_model=5):
    g = torch.Generator().manual_seed(0)
    sd = {}
    for layer in range(n_layers):
        sd[E.A_LOG.format(layer)] = torch.randn(n_heads, generator=g)
        sd[E.DT_BIAS.format(layer)] = torch.randn(n_heads, generator=g)
        sd[E.OUT_PROJ.format(layer)] = torch.randn(d_model, n_heads * width, generator=g).to(torch.bfloat16)
        sd[E.DOWN_PROJ.format(layer)] = torch.randn(d_model, d_mlp, generator=g).to(torch.bfloat16)
    return sd


def decay(a_log, s):
    return math.exp(-math.exp(a_log) * s)


def test_horizon_edit_raises_decay_to_the_power_c():
    sd = toy()
    heads = [(1, 2), (2, 0)]
    new = E.divide_horizon(sd, heads, 4096.0)
    for layer, head in heads:
        a0, a1 = float(sd[E.A_LOG.format(layer)][head]), float(new[E.A_LOG.format(layer)][head])
        assert abs(a1 - a0 - math.log(4096.0)) < 1e-5
        for s in (0.01, 0.3, 2.0):
            assert math.isclose(decay(a1, s), decay(a0, s) ** 4096.0, rel_tol=1e-3, abs_tol=1e-12)
        assert math.isclose(E.zero_input_horizon(new, layer, head) * 4096.0, E.zero_input_horizon(sd, layer, head),
                            rel_tol=1e-4)
    assert E.changed_tensors(sd, new) == {E.A_LOG.format(1): 1, E.A_LOG.format(2): 1}
    assert new[E.A_LOG.format(1)].dtype == torch.float32


def test_scale_column_changes_one_column():
    sd = toy()
    new = E.scale_column(sd, 1, 3, -12.0)
    k = E.DOWN_PROJ.format(1)
    assert torch.allclose(new[k][:, 3].float(), -12.0 * sd[k][:, 3].float(), rtol=1e-2)
    keep = [c for c in range(sd[k].shape[1]) if c != 3]
    assert torch.equal(new[k][:, keep], sd[k][:, keep]) and new[k].dtype == sd[k].dtype
    assert list(E.changed_tensors(sd, new)) == [k]
    zero = E.scale_column(sd, 1, 3, 0.0)[k][:, 3]
    assert torch.equal(zero.float(), torch.zeros_like(zero.float()))


def test_random_direction_has_the_size_of_the_scaled_write():
    sd = toy()
    k = E.DOWN_PROJ.format(2)
    w = sd[k][:, 1].float()
    new = E.random_direction_column(sd, 2, 1, -24.0, seed=89003)
    delta = new[k][:, 1].float() - w
    assert math.isclose(float(delta.norm()), 25.0 * float(w.norm()), rel_tol=2e-2)
    again = E.random_direction_column(sd, 2, 1, -24.0, seed=89003)
    assert torch.equal(new[k], again[k])


def test_zero_heads_and_matched_controls():
    sd = toy()
    new = E.zero_heads(sd, [(0, 1)])
    k = E.OUT_PROJ.format(0)
    assert torch.equal(new[k][:, 8:16].float(), torch.zeros(5, 8))
    assert torch.equal(new[k][:, :8], sd[k][:, :8]) and torch.equal(new[k][:, 16:], sd[k][:, 16:])
    heads = [(1, 0), (1, 1)]
    ctl = E.matched_controls(sd, heads)
    assert len(ctl) == 2 and not set(ctl) & set(heads) and len(set(ctl)) == 2 and all(layer == 1 for layer, _ in ctl)


def test_parse_and_format_heads():
    assert E.parse_heads("L12H12, L13H4") == [(12, 12), (13, 4)]
    assert E.format_heads(E.HORIZON_HEADS) == ["L12H12", "L13H4", "L14H7", "L14H9"]
