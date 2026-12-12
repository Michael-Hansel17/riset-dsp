"""Uncertainty and the decision rule.

Three ways to get an interval, all reported side by side:
  clip bootstrap     resample the test clips (10,000 times); seeds are averaged inside each sample.
  source bootstrap   resample whole source recordings (ESC-50 cuts several clips from one recording).
  fold t-interval    paired per-fold differences with the Nadeau-Bengio correction, which also counts
                     variation between training runs, not only between test clips.
A model counts as better only if the interval excludes 0 AND the difference is at least 2 points.
"""
import numpy as np
from scipy import stats as st

from . import config as C
from .metrics import class_labels, f1_batch, macro_f1


def interval(v, level):
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def bonferroni(n_comparisons, level=C.CI_LEVEL):
    return 1 - (1 - level) / n_comparisons


def decide(diff, lo, hi, min_diff=C.MIN_DIFFERENCE):
    if lo > 0 and diff >= min_diff:
        return "better"
    if hi < 0 and -diff >= min_diff:
        return "worse"
    return "not distinguishable"


def _bootstrap_values(y, P, n, seed, chunk=500):
    labels = class_labels(y)
    rng = np.random.RandomState(seed)
    return np.concatenate([f1_batch(y, P, rng.randint(0, len(y), (min(chunk, n - i), len(y))), labels)
                           for i in range(0, n, chunk)])


def bootstrap_f1(y, P, level=C.CI_LEVEL, n=C.N_BOOTSTRAP, seed=0):
    """(point, low, high) for one model. P: (n_clips,) or (seeds, n_clips) predicted classes."""
    y = np.asarray(y); P = np.atleast_2d(P)
    v = _bootstrap_values(y, P, n, seed)
    return (float(np.mean([macro_f1(y, p) for p in P])), *interval(v, level))


def bootstrap_diff(y, PA, PB, level=C.CI_LEVEL, n=C.N_BOOTSTRAP, seed=0, chunk=500):
    """(difference A - B, low, high) with the same resampled clips for both models."""
    y = np.asarray(y); PA = np.atleast_2d(PA); PB = np.atleast_2d(PB)
    labels = class_labels(y)
    rng = np.random.RandomState(seed)
    v = []
    for i in range(0, n, chunk):
        idx = rng.randint(0, len(y), (min(chunk, n - i), len(y)))
        v.append(f1_batch(y, PA, idx, labels) - f1_batch(y, PB, idx, labels))
    v = np.concatenate(v)
    point = float(np.mean([macro_f1(y, p) for p in PA]) - np.mean([macro_f1(y, p) for p in PB]))
    return (point, *interval(v, level))


def weighted_f1(y, P, Wt):
    """Seed-averaged macro-F1 for every row of clip weights Wt (R, n)."""
    labels = class_labels(y)
    out = np.zeros(Wt.shape[0])
    for p in P:
        f = np.zeros((Wt.shape[0], len(labels)))
        for j, k in enumerate(labels):
            tp = Wt @ ((p == k) & (y == k)).astype(float)
            fp = Wt @ ((p == k) & (y != k)).astype(float)
            fn = Wt @ ((p != k) & (y == k)).astype(float)
            d = 2 * tp + fp + fn
            f[:, j] = np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)
        out += f.mean(1)
    return out / len(P)


def source_bootstrap_weights(sources, n=C.N_BOOTSTRAP, seed=0):
    groups, idx = np.unique(sources, return_inverse=True)
    G = len(groups)
    rng = np.random.RandomState(seed)
    return rng.multinomial(G, np.full(G, 1 / G), size=n)[:, idx].astype(float), G


def corrected_fold_t(per_fold_diff, test_train_ratio, level):
    """Nadeau-Bengio corrected t-interval over k paired per-fold differences."""
    d = np.asarray(per_fold_diff)
    k = len(d)
    se = np.sqrt((1 / k + test_train_ratio) * d.var(ddof=1))
    t = st.t.ppf(1 - (1 - level) / 2, k - 1)
    return float(d.mean()), [float(d.mean() - t * se), float(d.mean() + t * se)]
