# Python translation of nne_estimate.m

# Must use scripts/export_trained_nne_for_python.m
# Original trained_nne.mat contains MATLAB MCOS objects

from __future__ import annotations
from dataclasses import dataclass
import json, warnings
import numpy as np
from scipy.io import loadmat
from .data_checks import data_checks
from .moments import moments


@dataclass
class PNNE:
    name: list
    dim: dict
    reg_lamda: np.ndarray
    stat: dict
    diff: dict
    net: object
    tree: object | None = None


def zscore_matlab(X):
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return X.copy(), np.array([]), np.array([])
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0, ddof=1)
    return (X - mu) / sigma, mu, sigma


def clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def name_active(names, p, a, c):
    active = [r"\alpha_0"] + [rf"\alpha_{i}" for i in range(1, a+1)] + \
             [r"\eta_0"] + [rf"\eta_{i}" for i in range(1, c+1)] + \
             [rf"\beta_{i}" for i in range(1, p+1)]
    return active


class FeedForwardNet:
    """Dense-network evaluator for exported MATLAB weights

    Expected JSON format:
    {"layers":[{"type":"fullyConnected","weights": [[...]], "bias": [...]},
                {"type":"relu"}, ...]}
    """
    def __init__(self, layers):
        self.layers = layers
    def predict(self, x):
        z = np.asarray(x, dtype=float)
        for layer in self.layers:
            typ = layer.get('type','').lower()
            if 'fully' in typ or typ in ('dense','linear'):
                W = np.asarray(layer['weights'], dtype=float)
                b = np.asarray(layer['bias'], dtype=float).ravel()
                # MATLAB fullyConnectedLayer computes W*x + b for column input.
                z = z @ W.T + b
            elif 'relu' in typ:
                z = np.maximum(z, 0)
            elif 'tanh' in typ:
                z = np.tanh(z)
            elif 'sigmoid' in typ:
                z = 1/(1+np.exp(-z))
            elif typ in ('input','featureinput',''):
                pass
            else:
                raise NotImplementedError(f"Unsupported exported layer type: {layer.get('type')}")
        return z


def load_exported_nne(path):
    """Load JSON artifact produced by scripts/export_trained_nne_for_python.m"""
    with open(path, 'r') as f:
        obj = json.load(f)
    net = FeedForwardNet(obj['net']['layers'])
    return PNNE(name=obj['name'], dim=obj['dim'], reg_lamda=np.array(obj['reg_lamda']),
                stat=obj.get('stat', {}), diff=obj.get('diff', {'q1': np.inf, 'q2': np.inf, 'w': []}),
                net=net, tree=None)


def load_original_matlab_nne(path):
    """Partial loader for original trained_nne.mat
    """
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    raise RuntimeError(
        "Original trained_nne.mat stores nne.net as a MATLAB dlnetwork MCOS object. "
        "Python cannot evaluate it directly. Run scripts/export_trained_nne_for_python.m "
        "inside MATLAB to export weights/metadata to JSON, then call load_exported_nne()."
    )


def nne_estimate(nne, Y, Xp, Xa=None, Xc=None, consumer_idx=None, se=False, se_repeats=50, checks=True):
    Y = np.asarray(Y, dtype=float)
    Xp = np.asarray(Xp, dtype=float)
    if consumer_idx is None:
        raise ValueError('consumer_idx is required')
    consumer_idx = np.asarray(consumer_idx).astype(int).ravel()
    n = int(consumer_idx[-1]) if consumer_idx.min() == 1 else int(consumer_idx[-1] + 1)
    J = int(len(consumer_idx) / n)
    Xa = np.zeros((n*J, 0)) if Xa is None or np.asarray(Xa).size == 0 else np.asarray(Xa, dtype=float)
    Xc = np.zeros((n, 0)) if Xc is None or np.asarray(Xc).size == 0 else np.asarray(Xc, dtype=float)
    if Y.shape[1] > 2:
        Y = Y[:, :2]

    if checks:
        _, buy_rate, srh_rate, num_srh, buy_n, srh_n = data_checks(Y, Xp, Xa, Xc, consumer_idx)
        if buy_rate == 0:
            raise ValueError('- there are no purchases.')
        if Xp.shape[1] < nne.dim['p'][0]: raise ValueError(f"- number of attributes in Xp must be at least {nne.dim['p'][0]}")
        if Xp.shape[1] > nne.dim['p'][1]: raise ValueError(f"- number of attributes in Xp must be at most {nne.dim['p'][1]}")
        if Xa.shape[1] > nne.dim['a'][1]: raise ValueError(f"- number of attributes in Xa must be at most {nne.dim['a'][1]}")
        if Xc.shape[1] > nne.dim['c'][1]: raise ValueError(f"- number of attributes in Xc must be at most {nne.dim['c'][1]}")

    rng = np.random.RandomState(1)
    k0 = rng.permutation(n)
    idx_rows = ((k0[:, None]) * J + np.arange(J)[None, :]).ravel(order='C')
    Y, Xp, Xa, Xc = Y[idx_rows, :], Xp[idx_rows, :], Xa[idx_rows, :], Xc[k0, :]

    result = _estimate(nne, Y, Xp, Xa, Xc, consumer_idx)
    out = {name: {'val': val} for name, val in zip(result['name'], result['val'])}

    if se:
        vals = []
        rng = np.random.RandomState(2)
        draws = rng.randint(0, n, size=(n, se_repeats))
        for r in range(se_repeats):
            k = draws[:, r]
            idx = ((k[:, None]) * J + np.arange(J)[None, :]).ravel(order='C')
            par_bt = _estimate(nne, Y[idx, :], Xp[idx, :], Xa[idx, :], Xc[k, :], consumer_idx)
            vals.append(par_bt['val'])
        se_vals = np.std(np.column_stack(vals), axis=1, ddof=1)
        for name, sev in zip(result['name'], se_vals):
            out[name]['se'] = sev
    return out


def _estimate(nne, Y, Xp, Xa, Xc, consumer_idx):
    n = Xc.shape[0]
    if n <= nne.dim['n'][1]:
        return _estimator(nne, Y, Xp, Xa, Xc, consumer_idx)
    blocks = int(np.ceil(n / nne.dim['n'][1]))
    m = int(np.ceil(n / blocks))
    pars = []
    J = Xp.shape[0] // n
    for b in range(blocks):
        kk = np.arange(b*m, min((b+1)*m, n))
        mask = np.isin((np.asarray(consumer_idx)-np.asarray(consumer_idx).min()), kk)
        ci = np.repeat(np.arange(1, len(kk)+1), J)
        pars.append(_estimator(nne, Y[mask, :], Xp[mask, :], Xa[mask, :], Xc[kk, :], ci))
    vals = np.mean(np.column_stack([p['val'] for p in pars]), axis=1)
    return {'name': pars[0]['name'], 'val': vals}


def _estimator(nne, Y, Xp, Xa, Xc, consumer_idx):
    Zp, mup, sigmap = zscore_matlab(Xp)
    Za, mua, sigmaa = zscore_matlab(Xa)
    Zc, muc, sigmac = zscore_matlab(Xc)
    p, a, c = Xp.shape[1], Xa.shape[1], Xc.shape[1]
    active = name_active(nne.name, p, a, c)
    mmt, sens = moments(Y, Zp, Za, Zc, consumer_idx, nne)
    pred_net = np.asarray(nne.net.predict(mmt)).ravel()
    # Assume exported net output order matches nne.name.
    name_to_idx = {nm: i for i, nm in enumerate(nne.name)}
    idx = [name_to_idx[nm] for nm in active]
    vals_std = pred_net[idx]
    vals = _rescale_estimate(active, vals_std, {'p': mup, 'a': mua, 'c': muc}, {'p': sigmap, 'a': sigmaa, 'c': sigmac})
    return {'name': active, 'val': vals, 'mmt_sens': sens, 'pred_diff': 0.0}


def _get(active, vals, name, default=0.0):
    return vals[active.index(name)] if name in active else default


def _rescale_estimate(active, vals, mu, sigma):
    a = len(mu['a']); c = len(mu['c']); p = len(mu['p'])
    alpha0 = _get(active, vals, r"\alpha_0")
    alpha = np.array([_get(active, vals, rf"\alpha_{i}") for i in range(1, a+1)])
    eta0 = _get(active, vals, r"\eta_0")
    eta = np.array([_get(active, vals, rf"\eta_{i}") for i in range(1, c+1)])
    beta = np.array([_get(active, vals, rf"\beta_{i}") for i in range(1, p+1)])

    out = [alpha0 - np.sum(alpha / sigma['a'] * mu['a']) if a else alpha0]
    out.extend((alpha / sigma['a']).tolist() if a else [])
    eta0_rescaled = eta0
    if c: eta0_rescaled -= np.sum(eta / sigma['c'] * mu['c'])
    if p: eta0_rescaled += np.sum(beta / sigma['p'] * mu['p'])
    out.append(eta0_rescaled)
    out.extend((eta / sigma['c']).tolist() if c else [])
    out.extend((beta / sigma['p']).tolist() if p else [])
    return np.asarray(out, dtype=float)
