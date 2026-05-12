# Python translation of moments.m

from __future__ import annotations
import numpy as np
from .reg_logit import reg_logit
from .reg_linear import reg_linear


def _mean(X): return np.mean(X, axis=0) if X.shape[1] else np.array([])
def _std_matlab(X): return np.std(X, axis=0, ddof=1) if X.shape[1] else np.array([])

def _group_sum(idx0, values, n):
    values = np.asarray(values)
    if values.ndim == 1:
        return np.bincount(idx0, weights=values, minlength=n)
    out = np.zeros((n, values.shape[1]))
    for j in range(values.shape[1]):
        out[:, j] = np.bincount(idx0, weights=values[:, j], minlength=n)
    return out


def moments(Y, Xp, Xa, Xc, consumer_idx, nne):
    Y = np.asarray(Y)
    Xp = np.asarray(Xp, dtype=float)
    Xa = np.asarray(Xa, dtype=float)
    Xc = np.asarray(Xc, dtype=float)
    if Xa.size == 0: Xa = np.zeros((Xp.shape[0], 0))
    if Xc.size == 0: Xc = np.zeros((int(np.asarray(consumer_idx).ravel()[-1]), 0))
    consumer_idx = np.asarray(consumer_idx).astype(int).ravel()
    idx0 = consumer_idx - consumer_idx.min()

    n = Xc.shape[0]
    J = Xp.shape[0] / n
    p, a, c = Xp.shape[1], Xa.shape[1], Xc.shape[1]

    ip = np.r_[np.ones(p, dtype=bool), np.zeros(int(nne.dim['p'][1] - p), dtype=bool)]
    ia = np.r_[np.ones(a, dtype=bool), np.zeros(int(nne.dim['a'][1] - a), dtype=bool)]
    ic = np.r_[np.ones(c, dtype=bool), np.zeros(int(nne.dim['c'][1] - c), dtype=bool)]
    lamda = np.asarray(nne.reg_lamda, dtype=float).ravel()

    ys = Y[:, 0].astype(bool)
    yb = Y[:, 1].astype(bool)

    ys_t = _group_sum(idx0, ys.astype(float), n)
    yb_t = _group_sum(idx0, yb.astype(float), n)
    Xp_t = _group_sum(idx0, Xp, n) / J
    Xa_t = _group_sum(idx0, Xa, n) / J

    Xp_s = Xp[ys, :]
    Xa_s = Xa[ys, :]
    Xc_s = Xc[idx0[ys], :]

    mu1 = np.array([np.mean(ys_t > 1), np.mean(ys_t), np.mean(np.log(ys_t)), np.mean(yb_t), np.mean(yb[ys])])

    def padded(vals, masks):
        mask = np.r_[tuple(masks), True]
        out = np.full(mask.size, np.nan)
        out[mask] = np.r_[vals, np.nan]
        return out

    mu2 = padded(np.r_[_mean(Xp_s), _mean(Xa_s), _mean(Xc_s)], [ip, ia, ic])
    mu3 = np.array([])
    mv1 = np.array([np.std(ys_t, ddof=1), np.std(np.log(ys_t), ddof=1)])
    mv2 = padded(np.r_[_std_matlab(Xp_s), _std_matlab(Xa_s), _std_matlab(Xc_s)], [ip, ia, ic])
    mv3 = padded(np.r_[_std_matlab(Xp_t), _std_matlab(Xa_t)], [ip, ia])

    if Xp_t.shape[1]: Xp_t = Xp_t[:, _std_matlab(Xp_t) >= 1e-4]
    if Xa_t.shape[1]: Xa_t = Xa_t[:, _std_matlab(Xa_t) >= 1e-4]

    X_o = np.column_stack([Xp, Xa, Xc[idx0, :], Xp_t[idx0, :], Xa_t[idx0, :]])
    X_s = np.column_stack([Xp_s, Xa_s, Xc_s])
    X_t = np.column_stack([Xc, Xp_t, Xa_t])

    mm1 = np.full((len(lamda), 1 + len(ip) + len(ia) + len(ic) + 1), np.nan)
    mm2 = np.full_like(mm1, np.nan)
    mm3 = np.full((len(lamda), 1 + len(ic) + 1), np.nan)
    mm4 = np.full_like(mm3, np.nan)
    mm5 = np.full_like(mm3, np.nan)

    for kk, lam in enumerate(lamda):
        cf1, ps1 = reg_logit(lam, X_o, ys, None)
        cf2, ps2 = reg_logit(lam, X_s, yb[ys], consumer_idx[ys])
        cf3, ps3 = reg_logit(lam, X_t, ys_t > 1, None)
        cf4, ps4 = reg_linear(lam, X_t, np.log(ys_t))
        cf5, ps5 = reg_logit(lam, X_t, yb_t, None)
        if not all([ps1, ps2, ps3, ps4, ps5]):
            return np.array([]), np.nan
        mask1 = np.r_[True, ip, ia, ic, True]
        mm1[kk, mask1] = np.r_[cf1[:p+a+c+1], np.nan]
        mm2[kk, mask1] = np.r_[cf2, np.nan]
        maskc = np.r_[True, ic, True]
        mm3[kk, maskc] = np.r_[cf3[:c+1], np.nan]
        mm4[kk, maskc] = np.r_[cf4[:c+1], np.nan]
        mm5[kk, maskc] = np.r_[cf5[:c+1], np.nan]

    concat = np.column_stack([mm1, mm2, mm3, mm4, mm5])
    sen = float(np.max(np.abs(np.diff(concat, axis=0)))) if concat.shape[0] > 1 else 0.0

    mmt = np.r_[mm1.ravel(order='F'), mm2.ravel(order='F'), mm3.ravel(order='F'),
                mm4.ravel(order='F'), mm5.ravel(order='F'), mu1, mu2, mu3, mv1,
                mv2, mv3, ip.astype(float), ia.astype(float), ic.astype(float), J, np.sqrt(n)]
    mmt = mmt[~np.isnan(mmt)]
    return mmt.reshape(1, -1), sen
