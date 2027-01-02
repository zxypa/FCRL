"""Joint center and half-width learning at 90% nominal coverage."""

import numpy as np
from scipy.optimize import minimize

METHODS = ("No-FB", "Signed", "Magnitude", "Anchor-G", "FCRL")
MEMORY, PERIOD = 320, 48
RIDGE, PENALTY = 0.1, 20.0
REFERENCE = np.array([1 / 3, 1 / 3, 1 / 3, 0.0])


def _lag(x, k=1):
    previous = np.zeros_like(x)
    previous[k:] = np.nan_to_num(x[:-k])
    return previous


def feedback(C, y, valid, method):
    """Return center and width features available just before each issuance."""
    median = np.median(C, axis=2)
    baseline = np.where(np.isfinite(median), median, C[:, :, 2])
    previous = np.where(_lag(valid), _lag(y), baseline)
    delta = previous - baseline
    # An error enters a feature only after its outcome has been revealed.
    errors = np.where(valid, y - median, 0.0)
    X = delta[..., None]
    G = np.abs(np.stack([_lag(errors), delta, _lag(errors, 24)], axis=-1))
    if method in ("No-FB", "Magnitude"):
        X = X[..., :0]
    if method in ("No-FB", "Signed"):
        G = G[..., :0]
    if method == "Anchor-G":
        X = previous[..., None]
    return X, G


def _refit(c, h, Y, x, g, params, reference, anchor):
    """Warm-start SLSQP on valid, complete pairs from a completed window."""
    split = 8 + x.shape[1]
    scale = max(h.mean(), 1e-10)

    def objective(p):
        a, b, d, w = p[:4], p[4:8], p[8:split], p[split:]
        error = (Y - c @ a) - x @ d
        half = h @ b + g @ w
        excess = np.abs(error) - half
        active = excess > 0
        dc = -PENALTY * np.sign(error) * active
        dh = 2.0 - PENALTY * active
        loss = (2 * half + PENALTY * np.maximum(excess, 0)).mean() / scale
        value = loss + RIDGE * np.sum((p - reference) ** 2)
        grad = np.r_[c.T @ dc, h.T @ dh, x.T @ dc, g.T @ dh] / (len(Y) * scale)
        return value, grad + 2 * RIDGE * (p - reference)

    def simplex(p):
        # Anchor-G treats the previous level as a fifth convex weight.
        return p[:4].sum() + (p[8] if anchor else 0.0) - 1

    bounds = ([(0, 1)] * 4 + [(0, None)] * 4
              + [(0 if anchor else -1, 1)] * x.shape[1] + [(0, None)] * g.shape[1])
    fit = minimize(objective, params, jac=True, method="SLSQP", bounds=bounds,
                   constraints=[dict(type="eq", fun=simplex)],
                   options={"maxiter": 100, "ftol": 1e-6})
    updated = fit.x if fit.success else params
    return updated, bool(fit.success), float(objective(updated)[0])


def predict(C, H, y, valid, method="FCRL"):
    """Replay one-step predictions, returning endpoints (2, T, N) and refits.

    Supply pre-issuance centers and half-widths (T, N, 4) in linear, boosting,
    retrieval, forest order, with labels and a scoring mask (T, N). The first
    row is scored. Each label becomes available only after its own prediction.
    """
    C, H, y = (np.asarray(a, dtype=float) for a in (C, H, y))
    v = np.asarray(valid, dtype=bool)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    if (y.ndim != 2 or C.shape != (*y.shape, 4) or H.shape != C.shape
            or v.shape != y.shape or not v.any()):
        raise ValueError("Inconsistent or empty panel")
    if np.any(H[v] < 0) or not np.isfinite(y[v]).all():
        raise ValueError("Invalid half-width or target")

    X, G = feedback(C, y, v, method)
    split = 8 + X.shape[-1]
    reference = np.r_[REFERENCE, REFERENCE, np.zeros(X.shape[-1] + G.shape[-1])]
    p = reference.copy()
    pred = np.empty((2, *y.shape))
    logs = []
    complete = v & np.isfinite(C + H).all(-1)

    for t in range(0, len(y), PERIOD):
        past = slice(max(0, t - MEMORY), t)
        ok = complete[past]
        if ok.any():
            training = [a[past][ok] for a in (C, H, y, X, G)]
            p, success, value = _refit(*training, p, reference, method == "Anchor-G")
            logs.append(dict(t=t, success=success, objective=value,
                             **{f"p{i}": q for i, q in enumerate(p)}))

        # Only the parameters are constant for the next block. The lagged
        # features change after every observation, including within the block.
        block = slice(t, t + PERIOD)
        center = C[block] @ p[:4] + (X[block] @ p[8:split] if X.shape[-1] else 0.0)
        half = H[block] @ p[4:8] + (G[block] @ p[split:] if G.shape[-1] else 0.0)
        pred[:, block] = [center - half, center + half]

    lo, hi = pred
    missing = ~np.isfinite(lo + hi)
    lo[missing] = (C[..., 2] - H[..., 2])[missing]
    hi[missing] = (C[..., 2] + H[..., 2])[missing]
    if not np.isfinite(pred[:, v]).all():
        raise ValueError("Retrieval fallback failed")
    return pred, logs
