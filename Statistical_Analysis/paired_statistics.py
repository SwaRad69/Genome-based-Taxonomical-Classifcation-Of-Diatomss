"""CPU statistics for aligned, fixed-label multiclass predictions."""

import numpy as np
from scipy.stats import binomtest


def label_counts(labels, classes, weights=None):
    labels = np.asarray(labels)
    if labels.ndim == 1:
        return np.bincount(labels, weights=weights, minlength=classes)
    offsets = classes * np.arange(len(labels))[:, None]
    return np.bincount(
        (labels + offsets).ravel(),
        weights=None if weights is None else weights.ravel(),
        minlength=classes * len(labels),
    ).reshape(-1, classes)


def macro_f1(truth, pred, classes, weights=None):
    support = label_counts(truth, classes, weights)
    predicted = label_counts(pred, classes, weights)
    true_positive = label_counts(truth, classes, (truth == pred) if weights is None
                                 else (truth == pred) * weights)
    denominator = support + predicted
    scores = np.divide(2 * true_positive, denominator, out=np.zeros_like(denominator, dtype=float),
                       where=denominator > 0)
    return scores.mean(axis=-1)


def mcnemar(truth, a, b):
    correct_a, correct_b = truth == a, truth == b
    both = int(np.count_nonzero(correct_a & correct_b))
    a_only = int(np.count_nonzero(correct_a & ~correct_b))
    b_only = int(np.count_nonzero(correct_b & ~correct_a))
    neither = len(truth) - both - a_only - b_only
    pvalue = binomtest(a_only, a_only + b_only, p=0.5).pvalue if a_only + b_only else 1.0
    return both, a_only, b_only, neither, pvalue


def permutation_test(truth, a, b, classes, draws=10_000, seed=42, batch=256):
    observed = macro_f1(truth, a, classes) - macro_f1(truth, b, classes)
    threshold = abs(observed) - 1e-12  # Include floating-point ties.
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, draws, batch):
        swap = rng.integers(0, 2, size=(min(batch, draws - start), len(truth))) == 1
        fixed_truth = np.broadcast_to(truth, swap.shape)
        randomized_a = macro_f1(fixed_truth, np.where(swap, b, a), classes)
        randomized_b = macro_f1(fixed_truth, np.where(swap, a, b), classes)
        extreme += np.count_nonzero(np.abs(randomized_a - randomized_b) >= threshold)
    return (1 + extreme) / (1 + draws)


def bootstrap_ci(truth, a, b, classes, draws=10_000, seed=42, batch=256, clusters=None):
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(truth == cls) for cls in range(classes)]
    distribution = np.empty(draws)
    if clusters is not None:
        # Every supplied cluster belongs to exactly one species.
        cluster_ids = [np.unique(clusters[rows], return_inverse=True) for rows in strata]
    for start in range(0, draws, batch):
        size = min(draws - start, batch)
        if clusters is None:
            # A singleton class always contributes the same row.
            pieces = [np.broadcast_to(rows, (size, 1)) if len(rows) == 1 else
                      rng.choice(rows, size=(size, len(rows)), replace=True)
                      for rows in strata]
            indices = np.concatenate(pieces, axis=1)
            delta = macro_f1(truth[indices], a[indices], classes) - macro_f1(
                truth[indices], b[indices], classes)
        else:
            weights = np.ones((size, len(truth)), dtype=int)
            for rows, (ids, inverse) in zip(strata, cluster_ids, strict=True):
                if len(ids) > 1:
                    counts = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=size)
                    weights[:, rows] = counts[:, inverse]
            fixed_truth = np.broadcast_to(truth, weights.shape)
            delta = macro_f1(fixed_truth, np.broadcast_to(a, weights.shape), classes, weights)
            delta -= macro_f1(fixed_truth, np.broadcast_to(b, weights.shape), classes, weights)
        distribution[start:start + size] = delta
    return tuple(np.quantile(distribution, [0.025, 0.975]))


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues, kind="stable")
    scaled = pvalues[order] * np.arange(len(pvalues), 0, -1)
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
    return adjusted
