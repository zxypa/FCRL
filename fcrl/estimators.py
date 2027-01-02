"""Four sequential residual interval estimators for fixed point forecasts."""

import logging

import numpy as np

logger = logging.getLogger(__name__)
ALPHA = 0.1
B = ALPHA / 2
B_GRID = np.round(np.arange(0, ALPHA + 1e-9, 0.01), 3)
NFEAT = 11
COLS = {"full": list(range(NFEAT))}


def reservoir_states(
    series: np.ndarray,
    hidden: int = 64,
    seed: int = 0,
    density: float = 0.2,
    sr: float = 0.9,
    leak: float = 0.8,
    in_scale: float = 0.5,
) -> np.ndarray:
    """Frozen ESN over the observed series, vectorised across nodes.

    series: (T, N). State at t uses series[0..t] only. ResCP's sampler uses
    states shifted by one row when querying the historical residual pool.
    """
    T, N = series.shape
    rng = np.random.default_rng(seed)
    w_ih = rng.choice([-1.0, 1.0], size=(hidden, N)) * in_scale
    w_hh = rng.uniform(-0.5, 0.5, size=(hidden, hidden))
    w_hh *= rng.random((hidden, hidden)) < density
    w_hh *= sr / max(np.max(np.abs(np.linalg.eigvals(w_hh))), 1e-9)
    X = np.zeros((hidden, N))
    out = np.empty((T, hidden, N), dtype=np.float32)
    for t in range(T):
        X = (1 - leak) * X + leak * np.tanh(w_ih * series[t][None, :] + w_hh @ X)
        out[t] = X
    return out


def _wquant(V: np.ndarray, w: np.ndarray, level) -> np.ndarray:
    """Weighted quantile per column of V (B x N) under weights w (B x N)."""
    b, n = V.shape
    lv = np.broadcast_to(np.asarray(level, dtype=float), (n,))
    order = np.argsort(V, axis=0, kind="stable")
    Vs = np.take_along_axis(V, order, axis=0)
    Ws = np.take_along_axis(w, order, axis=0)
    cum = np.cumsum(Ws, axis=0)
    cum /= np.maximum(cum[-1:], 1e-12)
    tgt = np.minimum(lv * (1.0 + 1.0 / max(b, 1)), 1.0)
    idx = (cum >= tgt[None, :]).argmax(axis=0)
    return Vs[idx, np.arange(n)]


def similarity_weights(a, state_now, T):
    # The reference uses a per-node pool norm and a joint query norm.
    bn = state_now / (np.linalg.norm(state_now) + 1e-12)
    sim = np.einsum("bnd,nd->bn", a, bn)
    sim = np.nan_to_num(sim, nan=-1.0)
    w = np.exp((sim - np.nanmax(sim, axis=0, keepdims=True)) / max(T, 1e-6))
    w = np.nan_to_num(w, nan=0.0)
    s = w.sum(axis=0, keepdims=True)
    return np.where(s > 0, w / np.maximum(s, 1e-12), 1.0 / len(w))


def rescp_interval(pool: np.ndarray, w: np.ndarray, b):
    lo = _wquant(pool, w, b)
    hi = _wquant(pool, w, 1.0 - b)
    return lo, hi


class Cell:
    def __init__(self, y, yhat, valid, cfg, states=None, residuals=None):
        self.y, self.yhat, self.valid = y, yhat, valid
        self.r = np.where(
            valid,
            (y.astype(np.float32) - yhat.astype(np.float32)).astype(float),
            np.nan,
        )
        self.t1, self.N = y.shape
        self.history = {}
        self.t0 = cfg["start"]
        self.retrospective = states is not None
        if self.retrospective:
            # The archive stores the original residuals before float32 subtraction.
            self.r = np.asfortranarray(np.where(valid, residuals, np.nan))
            self._states = states
            return
        ref = y[: max(64, cfg["warm"])]
        z = np.nan_to_num(
            (y - np.nanmean(ref, axis=0)) / (np.nanstd(ref, axis=0) + 1e-9)
        )
        Z = reservoir_states(z, **cfg["reservoir"]).transpose(0, 2, 1)
        self._states = Z

    def states(self, rows):
        # Each stored state includes its own residual. Both keys and queries
        # must therefore lag by one retained row, except the first warm-up key.
        return self._states[np.maximum(rows - 1, 0)]

    def scale(self, s: int) -> np.ndarray:
        pool = self.r[max(0, s - 512) : s]
        med = np.nanmedian(pool, axis=0)
        sc = 1.4826 * np.nanmedian(np.abs(pool - med), axis=0)
        sc = np.where(sc > 1e-9, sc, np.nanstd(pool, axis=0))
        return np.maximum(sc, 1e-9)


def _mean_abs(x):
    count = np.isfinite(x).sum(axis=0)
    return np.nansum(np.abs(x), axis=0) / np.maximum(count, 1)


def _history(c, s):
    """Scale-independent features at s. The training prefix is reused at refits."""
    if s not in c.history:
        short = _mean_abs(c.r[max(0, s - 24):s])
        long = _mean_abs(c.r[max(0, s - 160):s])
        change = np.zeros(c.N)
        if s >= 2:
            sd = np.nanstd(c.y[max(0, s - 64):s], axis=0) + 1e-9
            change = (c.y[s - 1] - c.y[s - 2]) / sd
        c.history[s] = np.stack([short / (long + 1e-12), change], axis=-1)
    return c.history[s]


def features(c, times, sc):
    """The row for s uses only lags of observations and residuals before s."""
    N = c.N
    z = np.zeros((len(times), N, NFEAT))
    for k in range(3):
        ok = times > k
        z[ok, :, k] = np.nan_to_num(c.r[times[ok] - k - 1] / sc)
    ok = times >= 3
    z[ok, :, 3] = np.nan_to_num((c.r[times[ok] - 1] - c.r[times[ok] - 2]) / sc)
    z[:, :, 4] = np.abs(z[:, :, 0])
    z[:, :, 5:7] = np.stack([_history(c, int(t)) for t in times])
    phase = 2 * np.pi * (times[:, None] % 24) / 24.0
    z[:, :, 7], z[:, :, 8] = np.sin(phase), np.cos(phase)
    if N > 1:
        r = np.ascontiguousarray(z[:, :, 0])
        mean = (r.sum(axis=1, keepdims=True) - r) / (N - 1)
        z[:, :, 9] = mean
        if N > 2:
            sq = ((r**2).sum(axis=1, keepdims=True) - r**2) / (N - 2)
            z[:, :, 10] = np.sqrt(np.maximum(sq - mean**2, 0.0))
    return np.clip(z, -8.0, 8.0)


def _pinball_beta(X, y, tau, lam=3.0, iters=25):
    Z = np.column_stack([np.ones(len(X)), X])
    d = Z.shape[1]
    pen = np.eye(d) * lam
    pen[0, 0] = 0.0
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    for _ in range(iters):
        r = y - Z @ beta
        w = np.where(r >= 0, tau, 1.0 - tau) / np.maximum(np.abs(r), 1e-6)
        w = np.minimum(w, 1e6)
        try:
            nb = np.linalg.solve(Z.T @ (Z * w[:, None]) + pen, Z.T @ (w * y))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(nb)):
            break
        beta = nb
    return beta


class LinExpert:
    def __init__(self, cols: str):
        self.cols = COLS[cols]
        self.beta = None
        self.sc = None

    def fit(self, Phi, Y, sc, min_rows=64):
        Phi = Phi[:, :, self.cols]
        n, N, F = Phi.shape
        self.beta = np.full((N, 2, 1 + F), np.nan)
        for i in range(N):
            X = Phi[:, i, :]
            yv = Y[:, i]
            ok = np.isfinite(X).all(1) & np.isfinite(yv)
            if ok.sum() < min_rows:
                continue
            bl = _pinball_beta(X[ok], yv[ok], B)
            bh = _pinball_beta(X[ok], yv[ok], 1 - B)
            if np.max(np.abs(bl)) > 500 or np.max(np.abs(bh)) > 500:
                continue
            self.beta[i, 0], self.beta[i, 1] = bl, bh
        self.sc = sc
        return self

    def predict(self, c: Cell, t: int):
        if self.beta is None:
            return None
        X = features(c, np.array([t]), self.sc)[0][:, self.cols]
        Z = np.column_stack([np.ones(c.N), X])
        ql = np.einsum("nf,nf->n", Z, self.beta[:, 0, :])
        qh = np.einsum("nf,nf->n", Z, self.beta[:, 1, :])
        ql, qh = np.clip(ql, -25.0, 25.0), np.clip(qh, -25.0, 25.0)
        return np.minimum(ql, -1e-9) * self.sc, np.maximum(qh, 1e-9) * self.sc


class GBMExpert:
    def __init__(self, cols: str, rng, max_iter=60, leaves=15, lr=0.1, min_leaf=40):
        self.cols = COLS[cols]
        self.kw = dict(
            max_iter=max_iter,
            max_leaf_nodes=leaves,
            learning_rate=lr,
            min_samples_leaf=min_leaf,
            early_stopping=False,
            random_state=rng,
        )
        self.models = None
        self.sc = None

    def fit(self, Phi, Y, sc, min_rows=400):
        from sklearn.ensemble import HistGradientBoostingRegressor as H

        Phi = Phi[:, :, self.cols]
        n, N, F = Phi.shape
        X = Phi.reshape(n * N, F)
        yv = Y.reshape(n * N)
        ok = np.isfinite(X).all(1) & np.isfinite(yv)
        self.sc = sc
        if ok.sum() < min_rows:
            self.models = None
            return self
        X, yv = X[ok], yv[ok]
        ms = []
        for tau in (B, 1 - B):
            m = H(loss="quantile", quantile=tau, **self.kw)
            m.fit(X, yv)
            ms.append(m)
        self.models = ms
        return self

    def predict(self, c: Cell, t: int):
        if self.models is None:
            return None
        X = features(c, np.array([t]), self.sc)[0][:, self.cols]
        ql = np.clip(self.models[0].predict(X), -25.0, 25.0)
        qh = np.clip(self.models[1].predict(X), -25.0, 25.0)
        return np.minimum(ql, -1e-9) * self.sc, np.maximum(qh, 1e-9) * self.sc


class RetExpert:
    def __init__(self, c):
        # Index complete rows once. Only the prefix strictly before t is queried.
        self.rows = np.flatnonzero(np.isfinite(c.r).all(axis=1))
        self.residuals = c.r[self.rows]
        self.pool = c.states(self.rows)
        for i in range(0, len(self.pool), 256):
            block = self.pool[i:i + 256]
            block /= np.linalg.norm(block, axis=-1, keepdims=True) + 1e-12

    def predict(self, c, t):
        n = self.rows.searchsorted(t)
        if n < 8:
            return None
        w = similarity_weights(self.pool[:n], c.states(t), T=0.1)
        return rescp_interval(self.residuals[:n], w, B)


def _leaf_tables(rf, Xtr, ytr):
    """Per-tree padded arrays of training targets per leaf + leaf sizes."""
    leaves = rf.apply(Xtr)  # (n, T)
    tables = []
    for m in range(leaves.shape[1]):
        ids = leaves[:, m]
        order = np.argsort(ids, kind="stable")
        ids_s = ids[order]
        y_s = ytr[order]
        uniq, start = np.unique(ids_s, return_index=True)
        sizes = np.diff(np.r_[start, len(ids_s)])
        L = int(sizes.max())
        tab = np.full((len(uniq), L), np.nan)
        for k, (st, sz) in enumerate(zip(start, sizes)):
            tab[k, :sz] = y_s[st : st + sz]
        index = {int(u): k for k, u in enumerate(uniq)}
        tables.append((tab, sizes.astype(float), index))
    return tables


def forest(c, w=10, pool=3000, refit=192, n_trees=50, min_leaf=20):
    from sklearn.ensemble import RandomForestRegressor

    N, n = c.N, c.t1 - c.t0
    lo = np.full((n, N), np.nan)
    hi = np.full((n, N), np.nan)

    for b0 in range(0, n, refit):
        b1 = min(n, b0 + refit)
        if b0 % (4 * refit) == 0:
            logger.info("  Quantile forest: step %d of %d", b0 + 1, n)
        t_ref = c.t0 + b0
        # training pairs (X_s, r_s), s from a rolling pool up to t_ref - 1
        s_lo = max(w + 1, t_ref - pool)
        s_list = np.arange(s_lo, t_ref)
        if len(s_list) < 64:
            continue
        ok = np.isfinite(c.r[s_list]).all(axis=1)
        s_list = s_list[ok]
        # (n_s, w, N) -> per node (n_s, w)
        Xtr = np.stack([np.nan_to_num(c.r[s - w : s, :]) for s in s_list])
        ytr = np.nan_to_num(c.r[s_list])
        q_t = np.arange(c.t0 + b0, c.t0 + b1)
        models = {}
        for i in range(N):
            rf = RandomForestRegressor(
                n_estimators=n_trees,
                min_samples_leaf=min_leaf,
                max_features=0.6,
                n_jobs=1,
                random_state=0,
                max_depth=None,
            )
            rf.fit(Xtr[:, :, i], ytr[:, i])
            models[i] = (rf, _leaf_tables(rf, Xtr[:, :, i], ytr[:, i]))

        # queries for the whole block, per node
        for i in range(N):
            rf, tables = models[i]
            Xq = np.stack([np.nan_to_num(c.r[t - w : t, i]) for t in q_t])  # (m, w)
            leaf_q = rf.apply(Xq)  # (m, T)
            m = len(q_t)
            T = len(tables)
            lmax = max(tb[0].shape[1] for tb in tables)
            vals = np.full((m, T, lmax), np.nan)
            wts = np.zeros((m, T, lmax))
            for k, (tab, sizes, index) in enumerate(tables):
                lk = leaf_q[:, k]
                for j, leaf in enumerate(lk):
                    r = index.get(int(leaf))
                    if r is None:
                        continue
                    sz = int(sizes[r])
                    vals[j, k, :sz] = tab[r, :sz]
                    wts[j, k, :sz] = 1.0 / (T * sz)
            flat_v = vals.reshape(m, -1)
            flat_w = wts.reshape(m, -1)
            order = np.argsort(flat_v, axis=1, kind="stable")
            v = np.take_along_axis(flat_v, order, axis=1)
            ww = np.take_along_axis(flat_w, order, axis=1)
            cum = np.cumsum(np.nan_to_num(ww), axis=1)
            cum /= np.maximum(cum[:, -1:], 1e-12)
            # candidate levels for all beta
            grid = np.linspace(0, ALPHA, 11) if c.retrospective else B_GRID
            lev_lo = grid
            lev_hi = 1 - ALPHA + grid
            qlo = np.stack(
                [
                    v[np.arange(m), np.minimum((cum >= L).argmax(1), v.shape[1] - 1)]
                    for L in lev_lo
                ]
            )
            qhi = np.stack(
                [
                    v[np.arange(m), np.minimum((cum >= L).argmax(1), v.shape[1] - 1)]
                    for L in lev_hi
                ]
            )
            width = qhi - qlo  # (len(beta), m)
            best = width.argmin(0)
            ql = qlo[best, np.arange(m)]
            qh = qhi[best, np.arange(m)]
            yh = c.yhat[q_t, i]
            lo[b0:b1, i] = yh + ql
            hi[b0:b1, i] = yh + qh

    return lo, hi


def _binning_rng(cfg):
    # Reproduce the random stream after upstream reservoir initialization.
    # Boosting subsamples large training panels to determine histogram bins.
    from scipy import sparse

    rng = np.random.RandomState(11111)
    n = cfg["reservoir"]["hidden"]
    sparse.rand(n, n, density=cfg["reservoir"]["density"], random_state=rng)
    rng.binomial(1, 0.5, size=(n, 1))
    return rng


def candidates(y, yhat, valid, cfg, *, states=None, residuals=None):
    """Build all four experts in chronological order, starting at cfg['start']."""
    c = Cell(y, yhat, valid, cfg, states, residuals)
    models = [LinExpert("full"), GBMExpert("full", _binning_rng(cfg)), RetExpert(c)]
    C = np.full((c.t1 - c.t0, c.N, 4), np.nan)
    H = np.full_like(C, np.nan)
    for i, t in enumerate(range(c.t0, c.t1)):
        if i % 768 == 0:
            logger.info("  Linear, boosting and retrieval: step %d of %d", i + 1, len(C))
        if i % 48 == 0 or i % 128 == 0:
            sc = c.scale(t)
            phi = features(c, np.arange(t), sc)
            Y = np.nan_to_num(c.r[:t] / sc)
            for model, period in zip(models, (48, 128)):
                if i % period == 0:
                    model.fit(phi, Y, sc)
        for j, model in enumerate(models):
            pair = model.predict(c, t)
            if pair is not None:
                l, h = yhat[t] + pair[0], yhat[t] + pair[1]
                C[i, :, j] = (l + h) / 2
                H[i, :, j] = abs(h - l) / 2
    l, h = forest(c)
    C[:, :, 3] = (l + h) / 2
    H[:, :, 3] = (np.abs(h - l) if c.retrospective else h - l) / 2
    return C, H

