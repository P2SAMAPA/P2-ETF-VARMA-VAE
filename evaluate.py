"""
evaluate.py  —  Do latent VARMA dynamics forecast ETF returns, and does the moving-average term add anything?

Methods and controls on identical (day, ETF) rows:
  varma_vae   the variational latent VARMA(1,1) model                  var_vae   the SAME model with B fixed at 0 (the paper's own ablation: isolates the MA term)
  roll_var    a ridge VAR on the last 60 days                          ar1       per-ETF AR(1) from the last 250 days
  roll_ridge / fixed_ridge / lgbm / momentum   the feature-based models of the earlier engines
The latent models ABSTAIN when early stopping finds no improvement over a zero forecast (IC counted as 0, no trade); the share of active days is reported.
Before every refit date the loadings come from a PCA of the past, the dynamics and the encoder correction are trained with early stopping on the last VAL_LEN days,
and every forecast uses only information through its day's close.
"""

import numpy as np
from scipy.stats import rankdata, norm
from typing import Dict, List

import config
import model as M

NF = config.N_FEAT
LATENT = ("varma_vae", "var_vae", "varma_raw")
COMPETITORS = ("var_vae", "roll_var", "ar1", "roll_ridge", "fixed_ridge", "lgbm", "momentum")


def tstat(x) -> float:
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(len(x)))) if sd > 0 else 0.0


def daily_ic(score, y, min_etfs=None):
    min_etfs = config.MIN_ETFS_PER_DAY if min_etfs is None else min_etfs
    out = np.full(score.shape[0], np.nan)
    ok = np.isfinite(score) & np.isfinite(y)
    for t in np.where(ok.sum(axis=1) >= min_etfs)[0]:
        m = ok[t]
        if np.ptp(score[t, m]) == 0:
            continue
        a, b = rankdata(score[t, m]), rankdata(y[t, m])
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        out[t] = (a * b).sum() / den if den > 0 else np.nan
    return out


def topn_series(score, ret_next, top_n=None, cost_bps=None):
    top_n = config.TOP_N if top_n is None else top_n
    cost_bps = config.TRADING_COST_BPS if cost_bps is None else cost_bps
    n = score.shape[0]
    gross, net = np.full(n, np.nan), np.full(n, np.nan)
    prev = None
    for t in range(n):
        m = np.isfinite(score[t]) & np.isfinite(ret_next[t])
        if m.sum() < config.MIN_ETFS_PER_DAY or np.ptp(score[t, m]) == 0:
            prev = None
            continue
        idx = np.where(m)[0]
        order = idx[np.argsort(-score[t, idx])][:top_n]
        g = ret_next[t, order].mean() - ret_next[t, idx].mean()
        repl = (top_n - len(set(order.tolist()) & prev)) / top_n if prev is not None else 0.0
        gross[t], net[t] = g, g - repl * cost_bps / 1e4
        prev = set(order.tolist())
    return gross, net


# ---------------------------------------------------------------------------
# Competitors
# ---------------------------------------------------------------------------
def _rows(panel, lo, hi):
    ok = panel["valid"][lo:hi] & np.isfinite(panel["y"][lo:hi])
    t, e = np.where(ok)
    return panel["X"][lo:hi][t, e][:, :NF], panel["y"][lo:hi][t, e]


def rolling_ridge(panel, days, K=config.ROLL_WINDOW, lam=config.ROLL_RIDGE_ALPHA):
    n, E = panel["valid"].shape
    mu = np.full((n, E), np.nan)
    for d in days:
        X, y = _rows(panel, max(d - K, 0), d)
        if len(y) < 40:
            continue
        beta = np.linalg.solve(X.T @ X + lam * np.eye(NF), X.T @ y)
        qi = np.where(panel["valid"][d])[0]
        mu[d, qi] = panel["X"][d, qi][:, :NF] @ beta
    return mu


def fixed_models(panel, starts, blocks, fit_lgbm=True):
    n, E = panel["valid"].shape
    mu_r = np.full((n, E), np.nan); mu_g = np.full((n, E), np.nan)
    for b0, days in zip(starts, blocks):
        X, y = _rows(panel, 0, b0)
        if len(y) < 500:
            continue
        beta = np.linalg.solve(X.T @ X + config.RIDGE_ALPHA * np.eye(NF), X.T @ y)
        gm = None
        if fit_lgbm:
            import lightgbm as lgb
            gm = lgb.LGBMRegressor(**config.LGBM_PARAMS).fit(X, y)
        for d in days:
            qi = np.where(panel["valid"][d])[0]
            Xq = panel["X"][d, qi][:, :NF]
            mu_r[d, qi] = Xq @ beta
            if gm is not None:
                mu_g[d, qi] = gm.predict(Xq)
    return mu_r, mu_g


def return_models(panel, days):
    """Ridge VAR on the last ROLL_WINDOW days and per-ETF AR(1) on the last AR_WINDOW days, both on the vol-scaled returns Z."""
    Z = panel["Z"]; n, E = Z.shape
    sv = np.full((n, E), np.nan); sa = np.full((n, E), np.nan)
    for d in days:
        t = np.arange(max(1, d - config.ROLL_WINDOW + 1), d + 1)
        if len(t) >= 30:
            Y, X = Z[t], Z[t - 1]
            A = np.linalg.solve(X.T @ X + config.VAR_RIDGE * np.eye(E), X.T @ Y).T
            sv[d] = A @ Z[d]
        t2 = np.arange(max(1, d - config.AR_WINDOW + 1), d + 1)
        if len(t2) >= 60:
            rho = (Z[t2] * Z[t2 - 1]).sum(0) / np.maximum((Z[t2 - 1] ** 2).sum(0), 1e-9)
            sa[d] = rho * Z[d]
    return sv, sa


def gate_today(panel: Dict, F: np.ndarray, last: int) -> bool:
    """The performance gate for day `last` (the day after the last realized return): did the model's realized out-of-sample forecasts of the last GATE_WINDOW days beat zero?"""
    Zr = panel["Z"]; mk = panel["zmask"] & panel["valid"]
    imp = []
    for s_ in range(max(0, last - config.GATE_WINDOW), last):
        if np.abs(F[s_]).sum() > 0 and mk[s_ + 1].sum() >= config.MIN_ETFS_PER_DAY:
            m_ = mk[s_ + 1]
            imp.append(float((Zr[s_ + 1][m_] ** 2 - (Zr[s_ + 1][m_] - F[s_][m_]) ** 2).sum()))
    return not (len(imp) >= config.GATE_MIN and np.mean(imp) <= 0)


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def eval_window(panel, eval_days=None):
    n = len(panel["dates"])
    ed = int(config.EVAL_YEARS * 252) if eval_days is None else eval_days
    d1 = n - 1
    return max(config.MIN_HISTORY_DAYS, d1 - ed), d1


def run_walk_forward(panel: Dict, eval_days: int = None, steps: int = None, fit_lgbm: bool = True, log=None, seed: int = 0) -> Dict:
    steps = config.STEPS if steps is None else steps
    d0, d1 = eval_window(panel, eval_days)
    starts = list(range(d0, d1, config.REFIT_DAYS))
    blocks = [list(range(b, min(b + config.REFIT_DAYS, d1))) for b in starts]
    n, E = panel["valid"].shape
    store = {k: np.full((n, E), np.nan) for k in ("varma_vae", "var_vae")}
    fraw = {k: np.zeros((n, E)) for k in ("varma_vae", "var_vae")}                 # the forecasts actually issued (out of sample), in vol units
    sdday = {k: np.full((n, E), np.nan) for k in ("varma_vae", "var_vae")}         # the predictive sd of the model that issued them
    active = {k: np.zeros(n, bool) for k in LATENT}
    snaps = {k: [] for k in ("varma_vae", "var_vae")}
    models = {}
    for bi, (b0, days) in enumerate(zip(starts, blocks)):
        lo = max(0, b0 - config.PCA_DAYS)
        X, Mk, _ = M.panel_arrays(panel, lo, b0 - lo)
        p0 = M.init_params(X, Mk, config.D_LATENT, seed + bi)
        for key, ma in (("varma_vae", 1.0), ("var_vae", 0.0)):
            p, hist = M.train_es(p0, panel, b0 - 1, steps, ma, seed=b0)
            r = M.filter_panel(p, panel, ma); sd = M.pred_sd(p)
            store[key][days] = (r["yhat"] / sd[None, :])[days]
            fraw[key][days] = r["yhat"][days]
            sdday[key][days] = sd[None, :]
            dyn = M.dynamics(p, ma)
            snaps[key].append({"b0": int(b0), "date": str(panel["dates"][b0].date()), "a": dyn["a"].tolist(), "b": dyn["b"].tolist(), "psi1": dyn["psi1"].tolist(), "s": dyn["s"].tolist(),
                               "best_step": int(max(hist, key=lambda h: h[1])[0])})
            models[key] = (p, ma)
        if log:
            log("  block %d-%d done (best steps varma %d, var %d)" % (days[0], days[-1], snaps["varma_vae"][-1]["best_step"], snaps["var_vae"][-1]["best_step"]))
    # the performance gate (causal): on day t, abstain if the model's REALIZED out-of-sample forecasts of the last GATE_WINDOW days did worse than zero
    Zr = panel["Z"]; mk = (panel["zmask"] & panel["valid"])
    gated = {}
    for key in ("varma_vae", "var_vae"):
        F = fraw[key]; gate = np.ones(n, bool)
        imp = np.full(n, np.nan)                                                   # improvement over a zero forecast of the forecast made at day s (target Z[s+1])
        for s_ in range(int(blocks[0][0]), int(blocks[-1][-1]) + 1):
            if s_ + 1 < n and mk[s_ + 1].sum() >= config.MIN_ETFS_PER_DAY:
                m_ = mk[s_ + 1]
                imp[s_] = float((Zr[s_ + 1][m_] ** 2 - (Zr[s_ + 1][m_] - F[s_][m_]) ** 2).sum())
        for t_ in range(int(blocks[0][0]), int(blocks[-1][-1]) + 1):
            past = imp[max(0, t_ - config.GATE_WINDOW):t_]                          # forecasts made at s < t whose targets Z[s+1] (s+1 <= t) are known at t
            past = past[np.isfinite(past)]
            if len(past) >= config.GATE_MIN and past.mean() <= 0:
                gate[t_] = False
        gated[key] = gate
        active[key] = gate & (np.abs(F).sum(axis=1) > 1e-12)
        store[key] = np.where(gate[:, None], store[key], 0.0)
    store["varma_raw"] = None
    allday = np.array([d for b in blocks for d in b])
    sv, sa = return_models(panel, allday)
    fr, fg = fixed_models(panel, starts, blocks, fit_lgbm=fit_lgbm)
    raw_sc = {k: np.full((n, E), np.nan) for k in ("varma_raw",)}
    raw_sc["varma_raw"][allday] = (fraw["varma_vae"][allday] / M.pred_sd(models["varma_vae"][0])[None, :])
    active["varma_raw"] = np.zeros(n, bool); active["varma_raw"][allday] = np.abs(fraw["varma_vae"][allday]).sum(axis=1) > 1e-12
    scores = {"varma_vae": store["varma_vae"], "var_vae": store["var_vae"], "varma_raw": raw_sc["varma_raw"], "roll_var": sv, "ar1": sa, "roll_ridge": rolling_ridge(panel, allday), "fixed_ridge": fr, "lgbm": fg,
              "momentum": np.where(panel["valid"], panel["X"][:, :, 2], np.nan)}
    return {"scores": scores, "active": active, "days": allday, "window": (d0, d1), "snapshots": snaps, "models": models, "gate": gated, "fraw": fraw, "sd": sdday}


def crps_gauss(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_skill(panel: Dict, r: Dict) -> Dict:
    """Probabilistic accuracy (the dimension the cited paper reports): mean CRPS of the Gaussian predictive N(yhat, sd^2) against the SAME spread with a zero mean
    (no dynamics), on the vol-scaled next-day returns of every out-of-sample day. Skill = 1 - CRPS_model / CRPS_zero; the paired t is on the daily difference."""
    Zr = panel["Z"]; mk = panel["zmask"] & panel["valid"]; n = Zr.shape[0]
    out = {}
    for key in ("varma_vae", "var_vae"):
        F, SD = r["fraw"][key], r["sd"][key]
        cm, c0 = [], []
        for s_ in r["days"]:
            if s_ + 1 < n and mk[s_ + 1].sum() >= config.MIN_ETFS_PER_DAY and np.isfinite(SD[s_]).all():
                m_ = mk[s_ + 1]; y = Zr[s_ + 1][m_]
                cm.append(crps_gauss(y, F[s_][m_], SD[s_][m_]).mean()); c0.append(crps_gauss(y, 0.0, SD[s_][m_]).mean())
        if cm:
            cm, c0 = np.array(cm), np.array(c0)
            out[key] = {"skill": float(1 - cm.mean() / c0.mean()), "t": tstat(c0 - cm), "crps_model": float(cm.mean()), "crps_zero": float(c0.mean())}
    return out


def summarize(panel: Dict, r: Dict) -> Dict:
    days = r["days"]
    mask = np.zeros(panel["valid"].shape[0], bool); mask[days] = True
    valid_day = np.isfinite(panel["y"]).sum(axis=1) >= config.MIN_ETFS_PER_DAY
    out = {"methods": {}, "paired": {}, "n_days": 0}
    ser = {}
    for k, sc in r["scores"].items():
        ic = daily_ic(sc, panel["y"]); gr, nt = topn_series(sc, panel["ret_next"])
        if k in LATENT:                                                        # abstention: no forecast = IC 0, no trade
            sil = mask & valid_day & ~r["active"][k]
            ic = np.where(sil, 0.0, ic); gr = np.where(sil, 0.0, gr); nt = np.where(sil, 0.0, nt)
        ser[k] = (ic, gr, nt)
        if not np.isfinite(ic[mask]).any():
            continue
        out["methods"][k] = {"ic_mean": float(np.nanmean(ic[mask])), "ic_t": tstat(ic[mask]), "gross_bps": float(np.nanmean(gr[mask]) * 1e4), "net_bps": float(np.nanmean(nt[mask]) * 1e4),
                             "net_t": tstat(nt[mask]), "n_days": int(np.isfinite(ic[mask]).sum()), "active_share": float(r["active"][k][mask].mean()) if k in r["active"] else 1.0}
    out["crps"] = crps_skill(panel, r)
    out["n_days"] = out["methods"].get("varma_vae", {}).get("n_days", 0)
    comp = [k for k in COMPETITORS if k in out["methods"]]
    out["best_competitor"] = max(comp, key=lambda k: out["methods"][k]["ic_mean"]) if comp else None
    for base in COMPETITORS:
        if "varma_vae" in ser and base in ser:
            d = (ser["varma_vae"][0] - ser[base][0])[mask]; dn = (ser["varma_vae"][2] - ser[base][2])[mask]
            out["paired"][base] = {"d_ic": float(np.nanmean(d)), "t": tstat(d), "d_net_bps": float(np.nanmean(dn) * 1e4), "net_t": tstat(dn)}
    return out


def verdict(summary: Dict) -> Dict:
    m = summary["methods"].get("varma_vae"); best = summary.get("best_competitor")
    pr = summary["paired"].get(best) if best else None
    if not m or not pr:
        return {"verdict": "Not enough data", "reason": "No walk-forward predictions."}
    act = m.get("active_share", 1.0)
    if m["ic_t"] >= config.IC_T_SUPPORTED and pr["t"] >= config.IC_T_SUPPORTED and m["net_bps"] > 0:
        v, why = "Supported", "Significant IC, beats the best competitor (%s), and the top-3 pays after costs." % best
    elif m["ic_t"] >= config.IC_T_SUGGESTIVE and pr["t"] >= config.IC_T_SUGGESTIVE:
        v, why = "Suggestive", "Some ranking information beyond the best competitor (%s)" % best + ("" if m["net_bps"] > 0 else ", but the daily top-3 does not pay after costs (%.1f bps/day)." % m["net_bps"])
    else:
        v, why = "Not supported", "The latent VARMA model does not rank ETFs better than the best competitor, %s (IC t = %.2f, paired dIC t = %.2f); it made a forecast on %.0f%% of days." % (best, m["ic_t"], pr["t"], 100 * act)
    return {"verdict": v, "reason": why, "best_competitor": best, "ic_mean": m["ic_mean"], "ic_t": m["ic_t"], "net_bps": m["net_bps"], "active_share": act, "vs_best": pr}


CODE_VERSION = "2026-12-05.1"      # a LITERAL in every module: if any file is from another release, trainer.py names it
