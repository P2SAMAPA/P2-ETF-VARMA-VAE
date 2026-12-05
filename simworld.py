"""
simworld.py  —  Synthetic ETF markets whose latent dynamics are a KNOWN VARMA(1,1).

x_t = amp * (w0 z_t + W_extra eps_extra_t) + v_t      one relevant latent factor z_t (an ARMA(1,1) with known (a, b)), two white-noise factors, noise v
z_t = a z_{t-1} + b eps_{t-1} + eps_t
Worlds (the four cases the engine is meant to tell apart):
  null        a = b = 0: the factor structure exists, nothing is forecastable
  persistent  a = 0.9, b = 0: a persistent move (positive autocorrelation that decays slowly)
  transient   a = 0, b = +0.6: a temporary shock that echoes once and fades
  reversal    a = 0, b = -0.6: a shock that REVERSES the next day
  change      reversal in the first half, persistent in the second: a CHANGE in the return-generating process
The amplitude is calibrated PER WORLD so that the share of each ETF's variance that is forecastable from the TRUE filter is about `target` (default 3%), so every world is equally detectable in principle.
Panels carry the real layout (Z, y, ret_next, random features X, conditions U).
"""

import numpy as np
import pandas as pd
from typing import Dict

import config

F, NF, DU = config.F_MAX, config.N_FEAT, config.U_DIM
PARAMS = {"null": (0.0, 0.0), "persistent": (0.9, 0.0), "transient": (0.0, 0.6), "reversal": (0.0, -0.6)}


def _arma(n, a, b, rng):
    e = rng.normal(size=n); z = np.zeros(n)
    for t in range(1, n):
        z[t] = a[t] * z[t - 1] + b[t] * e[t - 1] + e[t]
    m_next = np.zeros(n)                                         # E[z_{t+1} | F_t] = a_{t+1} z_t + b_{t+1} e_t
    return z, e


def make_world(kind: str, n: int = 1400, E: int = 20, target: float = 0.03, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    if kind == "change":
        a = np.where(np.arange(n) < n // 2, 0.0, 0.8); b = np.where(np.arange(n) < n // 2, -0.6, 0.0)
    else:
        a0, b0 = PARAMS[kind]; a = np.full(n, a0); b = np.full(n, b0)
    w0 = rng.normal(size=E)                                      # mixed-sign loadings: relative returns differ across ETFs
    Wx = rng.normal(size=(E, 2)) * 0.5
    z, e = _arma(n, a, b, rng)
    ex = rng.normal(size=(n, 2))
    # calibrate the amplitude PER WORLD so the forecastable share of each ETF's variance (from the TRUE filter) is about `target`; a first version
    # calibrated every world on the persistent configuration, which left the reversal/transient worlds ~12x less forecastable (0.25% instead of 3%)
    def _amp(a_, b_):
        rc = np.random.default_rng(10_000 + seed)
        zc, ec = _arma(6000, np.full(6000, a_), np.full(6000, b_), rc)
        mc = a_ * zc + b_ * ec                                    # E[z_{t+1} | F_t]
        Pp = np.mean(w0 ** 2) * np.var(mc); Pz = np.mean(w0 ** 2) * np.var(zc)
        return np.sqrt(target / max(Pp - target * Pz, 1e-6))
    if kind == "change":
        amp = np.where(np.arange(n) < n // 2, _amp(0.0, -0.6), _amp(0.8, 0.0))
    elif kind == "null":
        amp = np.full(n, _amp(0.9, 0.0))                          # same factor power as the persistent world, nothing forecastable
    else:
        amp = np.full(n, _amp(*PARAMS[kind]))
    x = amp[:, None] * (z[:, None] * w0[None, :] + ex @ Wx.T) + rng.normal(size=(n, E))
    Z = np.clip(x, -config.Z_CLIP, config.Z_CLIP)
    y = Z[1:] - Z[1:].mean(axis=1, keepdims=True)
    Y = np.vstack([y, np.full((1, E), np.nan)])
    ret_next = np.vstack([Z[1:] * 0.01, np.full((1, E), np.nan)])
    ar = np.zeros((n, E, NF)); en = rng.normal(size=(n, E, NF)); ar[0] = en[0]
    for t in range(1, n):
        ar[t] = 0.5 * ar[t - 1] + np.sqrt(1 - 0.25) * en[t]
    X = np.zeros((n, E, F)); X[:, :, :NF] = (ar - ar.mean(axis=1, keepdims=True)) / np.maximum(ar.std(axis=1, keepdims=True), 1e-9)
    Uc = np.zeros((n, DU)); ue = rng.normal(size=(n, DU)); Uc[0] = ue[0]
    for t in range(1, n):
        Uc[t] = 0.97 * Uc[t - 1] + np.sqrt(1 - 0.97 ** 2) * ue[t]
    return {"name": "SIM_" + kind, "dates": pd.bdate_range("2019-01-02", periods=n), "etfs": ["E%02d" % i for i in range(E)], "X": X.astype(np.float32),
            "valid": np.ones((n, E), bool), "y": Y, "ret_next": ret_next, "have_macro": True, "U": np.clip(Uc / Uc.std(axis=0), -4, 4).astype(np.float32),
            "Z": Z, "zmask": np.ones((n, E), bool), "true_a": a, "true_b": b, "true_w0": w0, "amp": float(np.mean(amp)), "kind": kind}
