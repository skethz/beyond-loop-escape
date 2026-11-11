"""BaseRule: choose GDN heads from the base model alone.

For every GDN head (layer L, head h) the head's memory is truncated alone (A_log[L][h] += ln 4096) and the change in
log p of the actual next token is measured, teacher-forced on the base model's own loop samples, at
  onset    positions [t*, t* + 64)           the first tokens after loop onset
  control  positions [t* - 1024, t* - 512)   ordinary reasoning before the loop
Score s(L, h) = mean onset change - mean control change. The four most negative heads are selected.
Input: the first 16 base generations, in file order, that loop with 2048 <= t* <= 8192.
The forward pass is run once in full; for each layer L the layers below L are replayed from a cache.
"""
import json
import math

import numpy as np

from .detector import detect, think_end

LO, HI, N_SAMPLES, N_SELECT = 2048, 8192, 16, 4
ONSET, CTL_FROM, CTL_TO = 64, 1024, 512
FACTOR = 4096.0


def load_model(checkpoint, device="cuda"):
    """Load a checkpoint in bfloat16 with eager attention (the settings of the paper's runs)."""
    import torch
    from transformers import AutoModelForCausalLM
    model, info = AutoModelForCausalLM.from_pretrained(
        str(checkpoint), dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager",
        key_mapping={r"^model\.language_model\.": "model."}, output_loading_info=True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), info
    return model.eval().to(device)


def select_samples(generations_path, close_id, n=N_SAMPLES):
    """Rows of a generations.jsonl file (fields id, sample, prompt_ids, token_ids) that qualify, in file order."""
    sel = []
    with open(generations_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            ids = r["token_ids"]
            t = detect(ids, think_end(ids, close_id))
            if t is not None and LO <= t <= HI and len(ids) >= t + ONSET + 1:
                sel.append({"id": r["id"], "sample": int(r.get("sample", 0)), "prompt_ids": list(r["prompt_ids"]),
                            "ids": list(ids[:t + ONSET + 1]), "onset": t})
            if len(sel) == n:
                break
    return sel


def score_heads(model, samples, progress=None):
    """Return (scores [n_gdn_layers, n_heads], gdn layer indices, diagnostics)."""
    import torch
    torch.set_grad_enabled(False)
    dev = next(model.parameters()).device
    real = model.model.layers
    gdn = [i for i, layer in enumerate(real) if hasattr(layer, "linear_attn")]
    nh = real[gdn[0]].linear_attn.A_log.shape[0]

    class Stub(torch.nn.Module):
        def __init__(self, box, last):
            super().__init__()
            self.box, self.last = box, last

        def forward(self, hidden_states, *a, **k):
            return self.box["h"] if self.last else hidden_states

    cache, flag = {}, {"on": False}
    hooks = [real[L - 1].register_forward_hook(
        (lambda L: lambda m, i, o: cache.__setitem__(L, o) if flag["on"] else None)(L)) for L in gdn if L > 0]
    boxes = {L: {"h": None} for L in gdn}
    stubs = {L: torch.nn.ModuleList([Stub(boxes[L], i == L - 1) for i in range(L)] + list(real[L:]))
             for L in gdn if L > 0}
    d_on = np.zeros((len(samples), len(gdn), nh), np.float32)
    d_ctl = np.zeros_like(d_on)
    delta = math.log(FACTOR)
    diag = {}
    for n, s in enumerate(samples):
        P, t = len(s["prompt_ids"]), s["onset"]
        x = torch.tensor([s["prompt_ids"] + s["ids"]], device=dev)
        pos = np.concatenate([np.arange(P + t - CTL_FROM, P + t - CTL_TO), np.arange(P + t, P + t + ONSET)])
        pi = torch.from_numpy(pos).to(dev)
        nxt = x[0, pi + 1]
        kind = np.concatenate([np.zeros(CTL_FROM - CTL_TO, bool), np.ones(ONSET, bool)])

        def lp_of(z):
            return torch.log_softmax(z.float(), -1).gather(1, nxt[:, None])[:, 0].cpu().numpy()

        model.model.layers = real
        flag["on"] = True
        base = lp_of(model(input_ids=x, use_cache=False, logits_to_keep=pi).logits[0])
        flag["on"] = False
        for j, L in enumerate(gdn):
            if L > 0:
                boxes[L]["h"] = cache[L]
                model.model.layers = stubs[L]
                if n == 0 and "partial_vs_full_max_abs" not in diag:
                    diag["partial_vs_full_max_abs"] = float(np.abs(
                        lp_of(model(input_ids=x, use_cache=False, logits_to_keep=pi).logits[0]) - base).max())
            A = real[L].linear_attn.A_log
            a0 = A.data.clone()
            for h in range(nh):
                A.data[h] = a0[h] + delta
                d = lp_of(model(input_ids=x, use_cache=False, logits_to_keep=pi).logits[0]) - base
                A.data.copy_(a0)
                d_on[n, j, h], d_ctl[n, j, h] = d[kind].mean(), d[~kind].mean()
            model.model.layers = real
        cache.clear()
        if progress:
            progress(n, t)
    for h in hooks:
        h.remove()
    return d_on.mean(0) - d_ctl.mean(0), gdn, diag


def rank_heads(scores, gdn):
    """Heads from most negative score upward, as (layer, head) pairs."""
    nh = scores.shape[1]
    order = np.argsort(scores.ravel())
    return [(int(gdn[i // nh]), int(i % nh)) for i in order]


def select(scores, gdn, k=N_SELECT):
    return rank_heads(scores, gdn)[:k]
