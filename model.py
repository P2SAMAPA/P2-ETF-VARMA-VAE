"""
model.py  —  Variational latent VARMA(1,1) dynamics (JAX).

Generative model, per day t (x_t: the E vol-scaled ETF returns, observed entries given by a mask):
    z_t = A z_{t-1} + B eps_{t-1} + eps_t ,   eps_t ~ N(0, S),   A = diag(tanh a_raw), B = diag(tanh b_raw), S = diag(s^2)
    x_t = W z_t + v_t ,                       v_t ~ N(0, D)
Filtering carries (z_{t-1}, eps_{t-1}); the prior mean of z_t is m_t = A z_{t-1} + B eps_{t-1}. The amortized encoder gives q(z_t) = N(mu_t, sq^2) with
    mu_t = m_t + G (x_t - W m_t) + correction(x_t - W m_t, m_t),   log sq = lsq0 + correction
where G and lsq0 are INITIALIZED at the exact conditional Gaussian posterior (so the amortized posterior starts exact; tested) and the correction network
starts at zero. Training maximizes the ELBO  E_q[log p(x_t | z_t)] - KL(q(z_t) || N(m_t, S))  plus the exact one-step predictive likelihood
x_t ~ N(W m_t, W S W' + D) (computed with the Woodbury identity on the observed entries).

FORECAST for day t+1, made at the close of t from (mu_t, eps_t = mu_t - m_t):  W (A mu_t + B eps_t), with the AR part W A mu_t and the MA part W B eps_t
reported separately; the predictive is Gaussian with covariance W S W' + D. Predictions use only information through t (tested).
"""

import numpy as np
import jax
import jax.numpy as jnp

import config

D_, H_ = config.D_LATENT, config.D_HID
LOG2PI = float(np.log(2 * np.pi))


def init_params(Zwin: np.ndarray, Mwin: np.ndarray, d: int = D_, seed: int = 0):
    """PCA initialization of the loadings on a window of vol-scaled returns (n,E) with observation mask (n,E); a = b = 0, unit innovations."""
    n, E = Zwin.shape
    Zc = Zwin * Mwin
    C = Zc.T @ Zc / max(n, 1)
    lam, vec = np.linalg.eigh(C)
    lam, vec = lam[::-1], vec[:, ::-1]
    floor = float(np.mean(lam[d:])) if E > d else 0.5 * float(lam[-1])
    W = vec[:, :d] * np.sqrt(np.maximum(lam[:d] - floor, 1e-3))
    Dv = np.maximum(np.diag(C) - (W ** 2).sum(axis=1), 0.2 * floor + 1e-3)
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    return {
        "W": jnp.asarray(W, jnp.float32), "log_D": jnp.asarray(np.log(Dv), jnp.float32), "a_raw": jnp.zeros(d), "b_raw": jnp.zeros(d), "log_s": jnp.zeros(d),
        "enc_w1": jax.random.normal(k1, (E + d, H_)) * (1.0 / np.sqrt(E + d)), "enc_b1": jnp.zeros(H_), "enc_w2": jnp.zeros((H_, 2 * d)),
    }


def make_step(use_ma: float):
    """One-day filter recursion. use_ma = 1.0: VARMA(1,1); 0.0: B fixed at 0 (the VAR-VAE ablation)."""

    def step(p, carry, inp):
        z_prev, e_prev = carry
        x, m, eps, dayok = inp
        d = z_prev.shape[0]
        a = jnp.tanh(p["a_raw"]); b = jnp.tanh(p["b_raw"]) * use_ma
        s2 = jnp.exp(2 * p["log_s"]); Dv = jnp.exp(p["log_D"])
        m_t = a * z_prev + b * e_prev                                                    # prior mean of z_t
        r = (x - p["W"] @ m_t) * m                                                        # innovation of the observation (observed entries only)
        nobs = jnp.maximum(m.sum(), 1.0)
        Wo = p["W"] * m[:, None]; Dinv = m / Dv
        Mq = jnp.diag(1.0 / s2) + Wo.T @ (Dinv[:, None] * Wo)                            # posterior precision of z_t given m_t and x_t (exact, conjugate)
        Sp = jnp.linalg.inv(Mq)
        G = Sp @ (Wo * Dinv[:, None]).T                                                   # exact gain, recomputed from the current W, D, S
        corr = jnp.tanh(jnp.concatenate([r, m_t]) @ p["enc_w1"] + p["enc_b1"]) @ p["enc_w2"]   # learned amortization correction (starts at zero)
        mu = m_t + G @ r + corr[:d]
        sq = jnp.exp(0.5 * jnp.log(jnp.maximum(jnp.diag(Sp), 1e-8)) + corr[d:])
        z = mu + sq * eps
        # ELBO terms
        res = (x - p["W"] @ z) * m
        ll = jnp.sum(m * (-0.5 * (LOG2PI + p["log_D"])) - 0.5 * res ** 2 / Dv * m)
        kl = jnp.sum(0.5 * jnp.log(s2) - jnp.log(sq) + (sq ** 2 + (mu - m_t) ** 2) / (2 * s2) - 0.5)
        # exact one-step predictive likelihood x_t ~ N(W m_t, W S W' + D) on the observed entries (Woodbury)
        u = Wo.T @ (Dinv * r)
        quad = jnp.sum(r * Dinv * r) - u @ (Sp @ u)
        logdet = jnp.sum(m * p["log_D"]) + jnp.linalg.slogdet(Mq)[1] + jnp.sum(jnp.log(s2))
        pred_ll = -0.5 * (nobs * LOG2PI + logdet + quad)
        loss = (-(ll - kl) - config.PRED_WEIGHT * pred_ll) / nobs
        e = z - m_t                                                                       # the inferred innovation eps_t
        ar, ma = a * z, b * e                                                             # the AR and MA contributions to z_{t+1}'s mean
        m_next = ar + ma
        return (z, e), {"loss": loss * dayok, "yhat": p["W"] @ m_next, "ar": ar, "ma": ma, "z": z, "eps": e, "pred_ll": pred_ll * dayok, "nobs": nobs * dayok}

    return step


_STEPS = {}


def _scan(p, use_ma, X, M, EPS, OK):
    st = _STEPS.setdefault(float(use_ma), make_step(float(use_ma)))
    d = p["a_raw"].shape[0]
    return jax.lax.scan(lambda c, i: st(p, c, i), (jnp.zeros(d), jnp.zeros(d)), (X, M, EPS, OK))


def window_loss(p, use_ma, X, M, EPS, OK, burn_mask):
    _, out = _scan(p, use_ma, X, M, EPS, OK)
    w = OK * burn_mask
    return (out["loss"] * burn_mask).sum() / jnp.maximum(w.sum(), 1.0)


def batch_loss(p, use_ma, X, M, EPS, OK, burn_mask):
    return jax.vmap(lambda *a: window_loss(p, use_ma, *a, burn_mask))(X, M, EPS, OK).mean()


def _adam_init(p):
    return {"m": jax.tree_util.tree_map(jnp.zeros_like, p), "v": jax.tree_util.tree_map(jnp.zeros_like, p), "t": jnp.zeros(())}


_TRAIN = {}
FROZEN = ("W", "log_D")        # SGD on the loadings/noise corrupts the PCA solution at this signal level (held-out likelihood fell); only dynamics + encoder correction train


def train_step_fn(use_ma: float, freeze: tuple = ()):
    key = (float(use_ma), tuple(freeze))
    if key in _TRAIN:
        return _TRAIN[key]

    @jax.jit
    def step(p, opt, lr, X, M, EPS, OK, burn_mask):
        loss, g = jax.value_and_grad(lambda pp: batch_loss(pp, use_ma, X, M, EPS, OK, burn_mask))(p)
        g = {k: (jnp.zeros_like(v) if k in freeze else v) for k, v in g.items()}
        gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
        g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, config.GRAD_CLIP / (gn + 1e-9)), g)
        t = opt["t"] + 1.0
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, opt["m"], g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b ** 2, opt["v"], g)
        upd = jax.tree_util.tree_map(lambda a, b: (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), m, v)
        p = {k: (p[k] if k in freeze else p[k] - lr * upd[k]) for k in p}
        return p, {"m": m, "v": v, "t": t}, loss

    _TRAIN[key] = step
    return step


def panel_arrays(panel, t0: int, T: int):
    """Z, observation mask and day-ok flags for days t0..t0+T-1."""
    sl = slice(t0, t0 + T)
    M = (panel["zmask"][sl] & panel["valid"][sl]).astype(np.float32)
    X = (panel["Z"][sl] * M).astype(np.float32)
    OK = (M.sum(axis=1) >= config.MIN_ETFS_PER_DAY).astype(np.float32)
    return X, M, OK


def sample_batch(panel, hi: int, rng, B=config.BATCH, T=config.T_WIN):
    """Training windows drawn with exponentially decaying weight on age (half-life RECENCY_HALF_LIFE days): after a change in the process the model
    learns the current one instead of an average of two (with uniform sampling it abstained entirely in a world that changes halfway)."""
    lo = 70
    if hi - T <= lo:
        return None
    starts = np.arange(lo, hi - T + 1)
    w = np.exp(-(hi - T - starts) * np.log(2) / config.RECENCY_HALF_LIFE) if config.RECENCY_HALF_LIFE else np.ones(len(starts))
    w = w / w.sum()
    X, M, OK = [], [], []
    for t0 in rng.choice(starts, size=B, p=w):
        x, m, ok = panel_arrays(panel, int(t0), T)
        X.append(x); M.append(m); OK.append(ok)
    d = config.D_LATENT
    EPS = rng.normal(size=(B, T, d)).astype(np.float32)
    return np.stack(X), np.stack(M), EPS, np.stack(OK)


def train(params, panel, hi: int, steps: int, use_ma: float, seed: int = 0, lr: float = None, freeze: tuple = FROZEN):
    lr = config.LR if lr is None else lr
    rng = np.random.default_rng(seed)
    step_fn = train_step_fn(float(use_ma), tuple(freeze))
    opt = _adam_init(params)
    burn = jnp.asarray((np.arange(config.T_WIN) >= config.BURN).astype(np.float32))
    p, losses = params, []
    for s in range(steps):
        b = sample_batch(panel, hi, rng)
        if b is None:
            break
        X, M, EPS, OK = (jnp.asarray(a) for a in b)
        cosine = 0.5 * (1 + np.cos(np.pi * s / max(steps, 1)))
        p, opt, l = step_fn(p, opt, lr * (0.1 + 0.9 * cosine), X, M, EPS, OK, burn)
        losses.append(float(l))
    return p, losses


_FILT = {}


def filter_panel(params, panel, use_ma: float):
    """Run the filter over the whole panel with the latent at its posterior mean. Row t of the outputs is what is known at the close of day t."""
    n, E = panel["valid"].shape
    X, M, OK = panel_arrays(panel, 0, n)
    key = float(use_ma)
    if key not in _FILT:
        st = make_step(key)

        @jax.jit
        def run(p, X, M, OK):
            d = p["a_raw"].shape[0]
            _, out = jax.lax.scan(lambda c, i: st(p, c, i), (jnp.zeros(d), jnp.zeros(d)), (X, M, jnp.zeros((X.shape[0], d)), OK))
            return out
        _FILT[key] = run
    out = _FILT[key](params, jnp.asarray(X), jnp.asarray(M), jnp.asarray(OK))
    return {k: np.asarray(v) for k, v in out.items()}


def train_es(params, panel, hi: int, steps: int, use_ma: float, val_len: int = config.VAL_LEN, eval_every: int = 50, seed: int = 0, freeze: tuple = FROZEN):
    """Early-stopped training: windows only from days <= hi - val_len; the best parameters on the held-out predictive likelihood of the last val_len days are kept."""
    def val_score(pp):
        r = filter_panel(pp, panel, use_ma)
        sl = slice(hi - val_len + 1, hi + 1)
        return float(r["pred_ll"][sl].sum() / max(r["nobs"][sl].sum(), 1.0))
    best, best_s, p, hist = params, val_score(params), params, []
    hist.append((0, best_s))
    done = 0
    while done < steps:
        n_ = min(eval_every, steps - done)
        p, _ = train(p, panel, hi - val_len, n_, use_ma, seed=seed + done, freeze=freeze)
        done += n_
        sc = val_score(p); hist.append((done, sc))
        if sc > best_s:
            best, best_s = p, sc
    return best, hist


def pred_sd(params):
    """Per-ETF predictive sd of the closed-form Gaussian: sqrt(diag(W S W' + D))."""
    W = np.asarray(params["W"]); s2 = np.exp(2 * np.asarray(params["log_s"])); Dv = np.exp(np.asarray(params["log_D"]))
    return np.sqrt((W ** 2 * s2[None, :]).sum(axis=1) + Dv)


def dynamics(params, use_ma: float = 1.0):
    """The latent dynamics in readable form: a, b, psi1 = a + b, innovation sd, half-life of the AR memory."""
    a = np.tanh(np.asarray(params["a_raw"])); b = np.tanh(np.asarray(params["b_raw"])) * use_ma
    return {"a": a, "b": b, "psi1": a + b, "s": np.exp(np.asarray(params["log_s"]))}


def classify(a: float, b: float) -> str:
    """Read one latent factor's (a, b): the four behaviours the engine is meant to tell apart (descriptive thresholds from config)."""
    psi1 = a + b
    if abs(a) < config.WHITE_THRESHOLD and abs(b) < config.WHITE_THRESHOLD:
        return "white noise"
    if a > config.PERSISTENT_A:
        return "persistent move"
    if psi1 < -config.PSI_THRESHOLD:
        return "shock that reverses"
    if psi1 > config.PSI_THRESHOLD:
        return "temporary shock (echoes then fades)"
    return "weak / mixed"


def save_params(p, path):
    np.savez(path, **{k: np.asarray(v) for k, v in p.items()})


def load_params(path):
    z = np.load(path)
    return {k: jnp.asarray(z[k]) for k in z.files}


CODE_VERSION = "2026-12-05.1"      # a LITERAL in every module: if any file is from another release, trainer.py names it
