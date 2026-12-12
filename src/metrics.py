"""Metrics on predicted class indices or probabilities.

macro-F1 averages the F1 of the classes that occur in the true labels, so every class counts equally.
"Alarm" means the predicted class is a risk class (config.RISK_CLASSES).
"""
import numpy as np

from . import config as C


def class_labels(y):
    return np.unique(np.asarray(y))


def macro_f1(y, p, labels=None):
    y, p = np.asarray(y), np.asarray(p)
    labels = class_labels(y) if labels is None else labels
    f = []
    for k in labels:
        tp = np.sum((p == k) & (y == k)); fp = np.sum((p == k) & (y != k)); fn = np.sum((p != k) & (y == k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def f1_batch(y, P, idx, labels=None):
    """macro-F1 for many bootstrap samples at once, averaged over seeds.
    y (n,), P (seeds, n) predicted classes, idx (B, n) resampled positions -> (B,)."""
    labels = class_labels(y) if labels is None else labels
    yb = y[idx]
    out = np.zeros(idx.shape[0])
    for s in range(P.shape[0]):
        pb = P[s][idx]
        f = np.zeros((idx.shape[0], len(labels)))
        for j, k in enumerate(labels):
            tp = np.sum((pb == k) & (yb == k), axis=1)
            fp = np.sum((pb == k) & (yb != k), axis=1)
            fn = np.sum((pb != k) & (yb == k), axis=1)
            d = 2 * tp + fp + fn
            f[:, j] = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
        out += f.mean(axis=1)
    return out / P.shape[0]


def recall_per_class(y, p, classes):
    y, p = np.asarray(y), np.asarray(p)
    return {c: float(np.mean(p[y == k] == k)) for k, c in enumerate(classes) if np.any(y == k)}


def confusion(y, p, n_classes):
    m = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    return m


def risk_indices(classes):
    return np.array([classes.index(c) for c in C.RISK_CLASSES if c in classes])


def is_alarm(pred, classes):
    return np.isin(pred, risk_indices(classes))


def false_alarm_and_miss(y, p, classes):
    """(share of non-risk clips that raise an alarm, share of risk clips that do not)."""
    y, p = np.asarray(y), np.asarray(p)
    risk_true, alarm = is_alarm(y, classes), is_alarm(p, classes)
    fa = float(np.mean(alarm[~risk_true])) if np.any(~risk_true) else float("nan")
    miss = float(np.mean(~alarm[risk_true])) if np.any(risk_true) else float("nan")
    return fa, miss


def risk_score(prob, classes):
    """Probability that a clip is a risk sound = 1 - total probability of the non-risk classes."""
    nonrisk = [k for k, c in enumerate(classes) if c not in C.RISK_CLASSES]
    return 1 - prob[..., nonrisk].sum(-1)


def ece(prob, y, n_bins=C.ECE_BINS):
    """Expected calibration error of the top-class confidence, plus the reliability-diagram bins."""
    conf, correct = prob.max(1), (prob.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    e = sum(np.sum(b == i) / len(y) * abs(correct[b == i].mean() - conf[b == i].mean())
            for i in range(n_bins) if np.any(b == i))
    bins = [dict(low=float(edges[i]), high=float(edges[i + 1]), n=int(np.sum(b == i)),
                 confidence=float(conf[b == i].mean()) if np.any(b == i) else None,
                 accuracy=float(correct[b == i].mean()) if np.any(b == i) else None) for i in range(n_bins)]
    return float(e), bins
