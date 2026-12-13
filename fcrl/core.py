"""Feedback-guided center and scale risk learning at 90% nominal coverage."""

import numpy as np
from scipy.optimize import minimize

ref = np.array([1 / 3, 1 / 3, 1 / 3, 0.0])


def complete(pair, C, H):
    l, h = pair
    ok = np.isfinite(l + h)
    return np.array(
        [
            np.where(ok, l, C[:, :, 2] - H[:, :, 2]),
            np.where(ok, h, C[:, :, 2] + H[:, :, 2]),
        ]
    )


def lag(x, k=1):
    z = np.zeros_like(x)
    z[k:] = np.nan_to_num(x[:-k])
    return z


def _fit(C, H, y, v):
    M = np.median(C, axis=2)
    M = np.where(np.isfinite(M), M, C[:, :, 2])
    prev = np.where(lag(v), lag(y), M)
    delta = prev - M
    E = np.where(v, y - np.median(C, axis=2), 0)
    A = lag(E)

    X = delta[..., None]
    G = abs(np.stack([A, delta, lag(E, 24)], -1))
    u = np.r_[ref, ref, np.zeros(X.shape[-1] + G.shape[-1])]
    p = u.copy()
    pred = np.empty((2, *y.shape))
    logs = []

    for t in range(0, len(y), 48):
        sl = slice(max(0, t - 320), t)
        f = slice(t, t + 48)

        def unpack(sl):
            ok = v[sl] & np.isfinite(C[sl] + H[sl]).all(-1) & np.isfinite(y[sl])
            return [a[sl][ok] for a in (C, H, y, X, G)]

        if t:
            c, h, Y, x, g = unpack(sl)
            s = max(h.mean(), 1e-10)

            def obj(p):
                a, b, d, w = p[:4], p[4:8], p[8 : 8 + x.shape[1]], p[8 + x.shape[1] :]
                err = (Y - c @ a) - x @ d
                hw = h @ b + g @ w
                ex = abs(err) - hw
                act = ex > 0
                dc = -20 * np.sign(err) * act
                dh = 2.0 - 20 * act
                val = (2 * hw + 20 * np.maximum(ex, 0)).mean() / s + 0.1 * sum(
                    (p - u) ** 2
                )
                gr = np.r_[c.T @ dc, h.T @ dh, x.T @ dc, g.T @ dh] / (
                    len(Y) * s
                ) + 0.2 * (p - u)

                return val, gr

            constraints = [dict(type="eq", fun=lambda p: p[:4].sum() - 1)]
            fit = minimize(
                obj,
                p,
                jac=True,
                method="SLSQP",
                constraints=constraints,
                bounds=[(0, 1)] * 4
                + [(0, None)] * 4
                + [(-1, 1)] * x.shape[1]
                + [(0, None)] * g.shape[1],
            )
            if fit.success:
                p = fit.x
            logs.append(
                dict(
                    t=t,
                    success=fit.success,
                    objective=obj(p)[0],
                    **{"p" + str(i): q for i, q in enumerate(p)}
                )
            )
        cen = C[f] @ p[:4] + X[f] @ p[8 : 8 + X.shape[2]]
        hw = H[f] @ p[4:8] + G[f] @ p[8 + X.shape[2] :]
        pred[:, f] = [cen - hw, cen + hw]
    return complete(pred, C, H), logs


def predict(C, H, y, valid):
    """C,H: time x node x 4 in linear/boosting/retrieval/forest order. Returns endpoints and refit log.
    The inputs must be one-step forecasts made before observing y[t].
    A label is usable after its own step. This is not a multi-step batch forecast.
    """
    C, H, y, v = (
        np.asarray(C, float),
        np.asarray(H, float),
        np.asarray(y, float),
        np.asarray(valid, bool),
    )
    if (
        C.shape != H.shape
        or y.ndim != 2
        or C.shape != (*y.shape, 4)
        or v.shape != y.shape
    ):
        raise ValueError("inconsistent panel dimensions")
    if np.any(H[v] < 0) or not np.isfinite(y[v]).all():
        raise ValueError("invalid half-width or target")
    if any(
        not np.any(
            v[max(0, t - 320) : t]
            & np.isfinite(C[max(0, t - 320) : t] + H[max(0, t - 320) : t]).all(-1)
        )
        for t in range(48, len(y), 48)
    ):
        raise ValueError("empty fit window outside validated protocol")
    pair, log = _fit(C, H, y, v)
    if not np.isfinite(pair[:, v]).all():
        raise ValueError("retrieval fallback failed")
    return pair, log
