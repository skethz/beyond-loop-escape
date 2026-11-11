"""Edits as operations on a checkpoint's state dict (name -> tensor), as loaded by safetensors.torch.load_file.

Every function returns a new dict that shares the untouched tensors with its input. Arithmetic follows the checkpoints
used in the paper: the decay parameter A_log is stored in float32 and edited in float64; MLP columns are edited in
float32 and cast back to the stored dtype.
"""
import math

import torch

A_LOG = "model.language_model.layers.{}.linear_attn.A_log"
DT_BIAS = "model.language_model.layers.{}.linear_attn.dt_bias"
OUT_PROJ = "model.language_model.layers.{}.linear_attn.out_proj.weight"
DOWN_PROJ = "model.language_model.layers.{}.mlp.down_proj.weight"

HORIZON_HEADS = [(12, 12), (13, 4), (14, 7), (14, 9)]   # the heads edited by Horizon (layer, head)
HORIZON_FACTOR = 4096.0


def parse_heads(text):
    """'L12H12,L13H4' -> [(12, 12), (13, 4)]."""
    out = []
    for s in text.replace(" ", "").split(","):
        layer, head = s.upper().lstrip("L").split("H")
        out.append((int(layer), int(head)))
    return out


def format_heads(heads):
    return [f"L{layer}H{head}" for layer, head in heads]


def divide_horizon(sd, heads, factor=HORIZON_FACTOR):
    """A_log += ln(factor) at the given heads: every decay factor alpha becomes alpha**factor."""
    out = dict(sd)
    for layer in sorted({layer for layer, _ in heads}):
        key = A_LOG.format(layer)
        t = sd[key].clone()
        for l2, head in heads:
            if l2 == layer:
                t[head] = (sd[key][head].double() + math.log(factor)).to(t.dtype)
        out[key] = t.contiguous()
    return out


def scale_column(sd, layer, column, scale):
    """Multiply one output column of an MLP down-projection by `scale` (n11-scale: layer 19, column 11, -12)."""
    key = DOWN_PROJ.format(layer)
    w = sd[key].float().clone()
    w[:, column] *= scale
    out = dict(sd)
    out[key] = w.to(sd[key].dtype).contiguous()
    if scale == 0:
        out[key][:, column] = 0.0   # +0.0 exactly
    return out


def random_direction_column(sd, layer, column, scale, seed):
    """Column := w + (scale - 1) * |w| * r, with r a fixed random unit vector: a write of the size of scale * w."""
    key = DOWN_PROJ.format(layer)
    w = sd[key][:, column].float()
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(w.shape, generator=g, dtype=torch.float32)
    r = r / r.norm()
    full = sd[key].float().clone()
    full[:, column] = w + (scale - 1) * float(w.norm()) * r
    out = dict(sd)
    out[key] = full.to(sd[key].dtype).contiguous()
    return out


def zero_heads(sd, heads):
    """Remove GDN heads: set their input columns of linear_attn.out_proj to 0."""
    out = dict(sd)
    for layer in sorted({layer for layer, _ in heads}):
        key = OUT_PROJ.format(layer)
        n_heads = sd[A_LOG.format(layer)].shape[0]
        t = sd[key].clone()
        width = t.shape[1] // n_heads
        assert width * n_heads == t.shape[1], t.shape
        for l2, head in heads:
            if l2 == layer:
                t[:, head * width:(head + 1) * width] = 0
        out[key] = t.contiguous()
    return out


def matched_controls(sd, heads):
    """For each head in turn, the not-yet-used head of the same layer with the nearest A_log (ties by index)."""
    used, out = set(heads), []
    for layer, head in heads:
        a = sd[A_LOG.format(layer)].float()
        c = min((k for k in range(a.shape[0]) if (layer, k) not in used), key=lambda k: (abs(float(a[k] - a[head])), k))
        used.add((layer, c))
        out.append((layer, c))
    return out


def zero_input_horizon(sd, layer, head):
    """tau = 1 / (exp(A_log) * softplus(dt_bias)): tokens over which the decay factors multiply to 1/e at zero input."""
    a = float(sd[A_LOG.format(layer)][head])
    b = float(sd[DT_BIAS.format(layer)][head])
    return 1.0 / (math.exp(a) * math.log1p(math.exp(b)))


def changed_tensors(base, edited):
    """Names of tensors that differ, with the number of changed entries."""
    return {k: int((edited[k].float() != base[k].float()).sum()) for k in base if not torch.equal(base[k], edited[k])}
