"""Evaluation at nominal coverage 0.90."""

import numpy as np

from .core import PENALTY


def winkler(lo, hi, truth):
    """Per-pair score in original units, including both tail penalties."""
    return hi - lo + PENALTY * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))


def common_aci(pair, y, valid):
    """One fresh adaptive level per setting. All updates follow issuance."""
    lo, hi = pair
    center, h = (lo + hi) / 2, (hi - lo) / 2
    width = h.copy()
    alpha = 0.1
    for t in range(len(y)):
        if t >= 48:
            hist = slice(max(0, t - 320), t)
            ok = valid[hist] & (h[hist] > 1e-12) & np.isfinite(center[hist] + h[hist])
            if ok.any():
                scores = np.abs(y[hist] - center[hist])[ok] / h[hist][ok]
                n = len(scores)
                k = min(n, max(1, int(np.ceil((n + 1) * (1 - alpha)))))
                width[t] = h[t] * np.partition(scores, k - 1)[k - 1]
        # Score the first 48 steps too. Never count missing labels as hits.
        if valid[t].any():
            missed = np.abs(y[t] - center[t]) > width[t]
            alpha = np.clip(alpha + 0.01 * (0.1 - missed[valid[t]].mean()), 0.001, 0.999)
    return np.stack([center - width, center + width])


def metrics(pair, y, valid):
    """Average over valid time-node pairs, in original units."""
    lo, hi = pair[:, valid]
    truth = y[valid]
    if not len(truth) or not np.isfinite(lo + hi + truth).all() or (hi < lo - 1e-10).any():
        raise ValueError("Empty or invalid evaluation panel")
    width = hi - lo
    loss = winkler(lo, hi, truth)
    hit = (lo <= truth) & (truth <= hi)
    return dict(n=len(truth), hits=int(hit.sum()), coverage=hit.mean(),
                winkler=loss.mean(), width=width.mean())


def paired_interval(fcrl, no_fb, y, valid):
    """95% paired block bootstrap interval for the score reduction in percent."""
    # Draw time blocks jointly for both methods and all nodes. Retain the tail.
    starts = np.arange(0, len(y), 48)
    n = len(starts)
    draws = np.random.default_rng(42).integers(n, size=(2000, n))

    def totals(pair):
        losses = np.where(valid, winkler(*pair, y), 0.0)
        blocks = np.add.reduceat(losses.sum(axis=1), starts)
        return blocks[draws].sum(axis=1)

    baseline = totals(no_fb)
    if (baseline <= 0).any():
        raise ValueError("Undefined score ratio for a bootstrap sample")
    return np.percentile(100 * (1 - totals(fcrl) / baseline), [2.5, 97.5])
