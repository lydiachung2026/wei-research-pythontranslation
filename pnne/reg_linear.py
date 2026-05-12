# Python translation of reg_linear.m

from __future__ import annotations
import numpy as np


def reg_linear(penalty, X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n = y.size
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = np.column_stack([np.ones(n), X])
    w = penalty * np.r_[0.0, np.ones(X.shape[1] - 1)]
    B = (X.T @ X) / n + 2 * np.diag(w)
    pass_flag = bool(np.min(np.linalg.eigvalsh((B + B.T) / 2)) > 1e-9)
    coef = ((y @ X) / n) @ np.linalg.inv(B)
    return coef, pass_flag
