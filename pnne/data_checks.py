# Python translation of data_checks.m

from __future__ import annotations
import numpy as np


def _as2d(x, rows=None):
    arr = np.asarray(x)
    if arr.size == 0:
        return np.zeros((rows or 0, 0), dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def data_checks(Y, Xp, Xa, Xc, consumer_idx):
    """
    Mirror MATLAB data_checks.m

    Returns pass_flag, buy_rate, srh_rate, num_srh, buy_n, srh_n
    """
    Y = _as2d(Y)
    Xp = _as2d(Xp)
    consumer_idx = np.asarray(consumer_idx).astype(int).ravel()
    if consumer_idx.size == 0:
        raise ValueError("- consumer_idx is empty.")

    n = int(consumer_idx[-1])
    # MATLAB consumer_idx is 1-based; support either but internally use 0-based below.
    if consumer_idx.min() == 0:
        idx0 = consumer_idx
        expected = np.repeat(np.arange(n), int(len(consumer_idx) / n))
    else:
        idx0 = consumer_idx - 1
        expected = np.repeat(np.arange(1, n + 1), int(len(consumer_idx) / n))

    count = np.bincount(idx0, minlength=n)
    J = int(count[0])

    if np.any(count == 0):
        raise ValueError('- consumer_idx should have consecutive numbers.')
    if np.ptp(count) > 0:
        raise ValueError('- current version requires the number of options to be constant across consumers.')
    if not np.array_equal(consumer_idx, expected):
        raise ValueError('- consumer_idx is not correct.')

    Xa = _as2d(Xa, rows=n * J)
    Xc = _as2d(Xc, rows=n)

    if Y.shape[1] != 2:
        raise ValueError('- number of columns of Y should be 2.')
    if Y.shape[0] != n * J:
        raise ValueError('- number of rows in Y should equal the length of consumer_idx')
    if not np.array_equal(Y, Y.astype(bool)):
        raise ValueError('- Y must be binary.')

    if Xp.shape[0] != n * J:
        raise ValueError('- number of rows in Xp should equal the length of consumer_idx')
    if Xa.shape[0] != n * J:
        raise ValueError('- number of rows in Xp should equal the length of consumer_idx')
    if Xc.shape[0] != n:
        raise ValueError('- number of rows in Xc should equal the number of consumers n.')

    if not (np.all(np.isfinite(Xp)) and np.all(np.isfinite(Xa)) and np.all(np.isfinite(Xc))):
        raise ValueError(' - X has missing or non-finite values.')

    ranges = []
    for X in (Xp, Xa, Xc):
        if X.shape[1] > 0:
            ranges.append(np.ptp(X, axis=0))
    if ranges and np.any(np.concatenate(ranges) == 0):
        raise ValueError(' - X has attributes without variations.')

    ys = Y[:, 0].astype(bool)
    yb = Y[:, 1].astype(bool)
    ys_t = np.bincount(idx0, weights=ys.astype(float), minlength=n)
    yb_t = np.bincount(idx0, weights=yb.astype(float), minlength=n)

    if np.max(yb_t) > 1:
        raise ValueError('- someone bought more than one options.')
    if np.min(ys_t) < 1:
        raise ValueError('- someone did not make the free search.')
    if np.any(yb & ~ys):
        raise ValueError('- someone bought an option without searching it.')

    buy_rate = float(np.mean(yb_t))
    srh_rate = float(np.mean(ys_t > 1))
    num_srh = float(np.mean(ys_t))
    buy_n = buy_rate * n
    srh_n = srh_rate * n

    pass_flag = (buy_n > 25 and buy_rate > 0.005 and buy_rate < 0.99 and
                 srh_n > 25 and srh_rate > 0.005 and num_srh < J - 1)
    return pass_flag, buy_rate, srh_rate, num_srh, buy_n, srh_n
