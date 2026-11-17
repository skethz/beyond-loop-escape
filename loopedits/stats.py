"""Paired problem-level bootstrap, as used for the bracketed intervals of the paper.

A condition is a dict problem id -> list of per-sample outcomes (0/1 or numbers). Samples are averaged within a problem;
problems are resampled with replacement; arms are compared on the same resampled problems.
"""
import numpy as np


def per_problem(outcomes, problems=None):
    """Mean outcome per problem, in a fixed problem order."""
    problems = sorted(outcomes) if problems is None else problems
    return np.array([float(np.mean(outcomes[p])) for p in problems])


def bootstrap_mean(values, n_boot=2000, seed=0, alpha=0.05):
    """[mean, lower, upper] of a per-problem vector."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[idx].mean(1)
    return [float(values.mean()), float(np.percentile(boot, 50 * alpha)), float(np.percentile(boot, 100 - 50 * alpha))]


def paired_difference(arm, base, n_boot=2000, seed=0, alpha=0.05):
    """[difference, lower, upper] of arm minus base over the problems both hold."""
    problems = sorted(set(arm) & set(base))
    return bootstrap_mean(per_problem(arm, problems) - per_problem(base, problems), n_boot, seed, alpha)


def bonferroni_alpha(alpha, n_statements):
    return alpha / n_statements


def share_of(part, whole, n_boot=2000, seed=0, alpha=0.05):
    """Ratio of two paired per-problem effects (mean(part) / mean(whole)) with a bootstrap interval."""
    part, whole = np.asarray(part, dtype=float), np.asarray(whole, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(part), size=(n_boot, len(part)))
    boot = part[idx].mean(1) / whole[idx].mean(1)
    return [float(part.mean() / whole.mean()), float(np.percentile(boot, 50 * alpha)),
            float(np.percentile(boot, 100 - 50 * alpha))]


def headroom_bound(loop_share, rescued_accuracy, eps_normal=0.0, eps_loop=0.0):
    """Upper bound on the gain of an edit that acts only on loops (Headroom theorem of the paper).

    loop_share is D_B of the theorem: the share of samples that reach the token limit, with or without a
    detected loop, not the detected loop share; eps_loop is epsilon_L, the accuracy of samples that reach the limit under
    the edit."""
    return eps_normal + eps_loop + loop_share * rescued_accuracy


def loop_mediation(L0, aL0, aN0, L1, aL1, aN1):
    """Exact split of an accuracy change into (loop-share term, change inside loops, change outside loops)."""
    return (L1 - L0) * (aL0 - aN0), L1 * (aL1 - aL0), (1 - L1) * (aN1 - aN0)
