"""Verbatim-loop detector on generated token ids.

Every STEP tokens, at position t (exclusive end), the window ids[t-W:t] is a loop if the same W-token window already
started at least MIN_PRIOR times at some s < t-W (overlapping occurrences count, so short-period cycles are caught).
Only ids before the first end-of-thinking token are scanned. Exact byte comparison; no hashing.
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
    """Index of the first end-of-thinking token, or len(ids) when the thinking never closes."""
    try:
        return ids.index(close_id)
    except ValueError:
        return len(ids)


def period(ids, t):
    """Smallest shift under which the window detected at t repeats."""
    b = np.asarray(ids[:t], dtype=np.int32).tobytes()
    win = b[(t - W) * 4:t * 4]
    end = (t - 1) * 4
    while True:
        i = b.rfind(win, 0, end)
        assert i >= 0
        if i % 4 == 0:
            return (t - W) - i // 4
        end = i + len(win) - 1


def loop_share(rows, close_id):
    """Fraction of generations (lists of token ids) with a detection."""
    hits = [detect(r, think_end(r, close_id)) is not None for r in rows]
    return sum(hits) / len(hits)
