"""Causal verbatim-loop detector D on generated token ids.

Every STEP tokens, at position t (exclusive end), the window ids[t-W:t] is a loop
if the same W-token window already started at least MIN_PRIOR times at some
s < t-W (overlapping occurrences count, so short-period cycles are caught).
Only ids before the first </think> are scanned. Exact byte comparison; no hashing.
"""
from collections import Counter

import numpy as np

W = 64
STEP = 32
MIN_PRIOR = 2


def detect(ids, think_end=None, start=0):
    """Return the first detection position t (> start) or None."""
    n = len(ids) if think_end is None else think_end
    if n < (MIN_PRIOR + 1) * W:
        return None
    b = np.asarray(ids[:n], dtype=np.int32).tobytes()
    counts = Counter()
    added = 0
    first = max((MIN_PRIOR + 1) * W, start + 1)
    first = ((first + STEP - 1) // STEP) * STEP
    for t in range(first, n + 1, STEP):
        while added <= t - W - 1:
            counts[b[added * 4:(added + W) * 4]] += 1
            added += 1
        if counts[b[(t - W) * 4:t * 4]] >= MIN_PRIOR:
            return t
    return None


def think_end(ids, close_id):
    try:
        return ids.index(close_id)
    except ValueError:
        return len(ids)


def _self_test():
    # 300 distinct tokens: no loop. Then a 20-token cycle repeated: detected inside the cycle region.
    distinct = list(range(1000, 1300))
    assert detect(distinct) is None
    cyc = list(range(5000, 5020))
    seq = distinct + cyc * 30
    t = detect(seq)
    assert t is not None and len(distinct) < t <= len(distinct) + W + 3 * 20 + STEP, t
    assert detect(seq, think_end=len(distinct) + 20) is None
    assert detect(seq, start=t) is None or detect(seq, start=t) > t
    print("loopdetect self-test ok", t)


if __name__ == "__main__":
    _self_test()
