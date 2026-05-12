# Python translation of reg_logit.m

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def _loss_binary(beta, X, y, penalty):
    n = y.size
    w = penalty * np.r_[0.0, np.ones(X.shape[1] - 1)]
    v = X @ beta
    # MATLAB expression: e=exp(-v); s=e+1; val=(-sum(v(y))+sum(v)+sum(log(s)))/n
    # Use logaddexp for stability but same mathematical value.
    val = (-np.sum(v[y]) + np.sum(np.logaddexp(v, 0.0))) / n + np.sum(w * beta**2)
    # Q = X ./ (exp(-v)+1) = X * sigmoid(v)
    q_weight = 1.0 / (np.exp(-v) + 1.0)
    Q = X * q_weight[:, None]
    grad = (-np.sum(X[y, :], axis=0) + np.sum(Q, axis=0)) / n + 2 * w * beta
    hess = ((X - Q).T @ Q) / n + 2 * np.diag(w)
    hess = (hess + hess.T) / 2
    return val, grad, hess


def _loss_multi(beta, X, y, idx0, n_groups, penalty):
    w = penalty * np.r_[0.0, np.ones(X.shape[1] - 1)]
    v = X @ beta
    e = np.exp(v)
    s = np.bincount(idx0, weights=e, minlength=n_groups) + 1.0
    val = (-np.sum(v[y]) + np.sum(np.log(s))) / n_groups + np.sum(w * beta**2)
    q_weight = e / s[idx0]
    Q = X * q_weight[:, None]
    grad = (-np.sum(X[y, :], axis=0) + np.sum(Q, axis=0)) / n_groups + 2 * w * beta
    # H = sparse(idx, obs, 1)*Q in MATLAB: group sums of Q
    H = np.zeros((n_groups, X.shape[1]))
    np.add.at(H, idx0, Q)
    hess = (X.T @ Q - H.T @ H) / n_groups + 2 * np.diag(w)
    hess = (hess + hess.T) / 2
    return val, grad, hess


def _minimize(fun, beta0):
    def f(b): return fun(b)[0]
    def g(b): return fun(b)[1]
    def h(b): return fun(b)[2]
    res = minimize(f, beta0, method='trust-exact', jac=g, hess=h,
                   options={'gtol': 1e-8, 'maxiter': 1000})
    if not res.success:
        # fminunc can succeed where trust-exact is picky; try BFGS fallback.
        res = minimize(f, beta0, method='BFGS', jac=g,
                       options={'gtol': 1e-8, 'maxiter': 2000})
    beta = np.asarray(res.x, dtype=float)
    H = h(beta)
    pass_flag = bool(res.success and np.min(np.linalg.eigvalsh(H)) > 1e-9)
    return beta, pass_flag, H


def reg_logit(penalty, X, y, consumer_idx=None):
    m = int(1e4)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y).astype(bool).ravel()
    X = np.column_stack([np.ones(y.size), X])
    coef = np.zeros(X.shape[1])

    if consumer_idx is None or len(np.asarray(consumer_idx).ravel()) == 0:
        n = y.size
        if n > m:
            n1 = int(np.count_nonzero(y)); n0 = n - n1
            m1 = int(min(n1, max(m - n0, m / 2)))
            m0 = int(m - m1)
            i = np.r_[np.flatnonzero(y)[:m1], np.flatnonzero(~y)[:m0]]
            coef, _, _ = _minimize(lambda b: _loss_binary(b, X[i, :], y[i], penalty), coef)
            coef[0] = coef[0] - np.log(n0 / n1 * m1 / m0)
        coef, pass_flag, _ = _minimize(lambda b: _loss_binary(b, X, y, penalty), coef)
        return coef, pass_flag

    ci = np.asarray(consumer_idx).astype(int).ravel()
    idx0 = ci - ci.min()  # handles MATLAB 1-based or Python 0-based contiguous groups
    n_groups = int(idx0.max() + 1)
    if n_groups > m:
        t = np.bincount(idx0, weights=y.astype(float), minlength=n_groups)
        m1 = int(max(1, np.floor(np.mean(t) * m)))
        m0 = int(m - m1)
        k = np.r_[np.flatnonzero(t)[:m1], np.flatnonzero(~t.astype(bool))[:m0]]
        mask = np.isin(idx0, k)
        # grp2idx: remap selected groups to 0..K-1 in sorted order of appearance/value.
        uniq = np.unique(idx0[mask])
        remap = {old: new for new, old in enumerate(uniq)}
        idx_sub = np.array([remap[z] for z in idx0[mask]], dtype=int)
        coef, _, _ = _minimize(lambda b: _loss_multi(b, X[mask, :], y[mask], idx_sub, len(uniq), penalty), coef)
    coef, pass_flag, _ = _minimize(lambda b: _loss_multi(b, X, y, idx0, n_groups, penalty), coef)
    return coef, pass_flag
