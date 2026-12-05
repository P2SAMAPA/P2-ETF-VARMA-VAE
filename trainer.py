"""
trainer.py  —  P2 VARMA-VAE

Each run, per universe:
  1. build the panel (vol-scaled returns Z, 13 features for the feature-based competitors);
  2. walk-forward over the last EVAL_YEARS: before every refit date the loadings come from a PCA of the past, the latent VARMA dynamics and the encoder correction
     are trained with early stopping (the model and its B = 0 ablation), every forecast uses only information through its day's close, and a causal performance gate
     makes the model abstain when its own realized out-of-sample forecasts have recently done worse than zero; scored against the ridge VAR, per-ETF AR(1) and the
     feature-based models of the earlier engines;
  3. fit once more on all history and read the latent state: each factor's dynamics (a, b, a+b), its current level and last innovation, the AR and MA contributions
     to tomorrow's forecast, a plain-language reading, today's ranking (or the reason the model is silent), and a process-change monitor.
"""

import os
import sys
import json
import logging
import warnings
from datetime import datetime
from typing import Dict
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import features as FE
import model as M
import evaluate as E

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

CODE_VERSION = "2026-12-05.1"

# what trainer.py needs from each module; a stale file is reported by name instead of failing deep inside a run
REQUIRED = {"config": ("GATE_WINDOW", "RECENCY_HALF_LIFE", "D_LATENT"), "model": ("classify", "train_es", "filter_panel", "dynamics", "pred_sd"),
            "evaluate": ("gate_today", "crps_skill", "run_walk_forward", "summarize", "verdict"), "features": ("build_panel",)}


def check_versions():
    mods = {"config": config, "features": FE, "model": M, "evaluate": E}
    problems = []
    for name, m in mods.items():
        if getattr(m, "CODE_VERSION", None) != CODE_VERSION:
            problems.append("%s.py is version %s, expected %s" % (name, getattr(m, "CODE_VERSION", "unknown (very old)"), CODE_VERSION))
        for sym in REQUIRED.get(name, ()):
            if not hasattr(m, sym):
                problems.append("%s.py is missing %s (an older copy)" % (name, sym))
    if problems:
        raise RuntimeError("Files from different releases — replace ALL files with the latest zip. " + "; ".join(problems))


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _clean(d):
    if isinstance(d, dict):
        return {str(k): _clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_clean(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return _f(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    return d


def read_state(tag: str, z: float, eps: float, s: float, ar: float, ma: float) -> str:
    shock = abs(eps) / max(s, 1e-9)
    if tag == "persistent move":
        return "Persistent move: the factor level is %+.2f and its own memory contributes %+.3f to tomorrow's factor move." % (z, ar)
    if tag == "shock that reverses":
        return ("A recent shock of %+.1f innovation-sd is expected to reverse (MA contribution %+.3f)." % (eps / max(s, 1e-9), ma)) if shock >= 1.0 else "Reversal dynamics, but no sizeable recent shock (last innovation %+.1f sd)." % (eps / max(s, 1e-9))
    if tag.startswith("temporary shock"):
        return ("A shock of %+.1f innovation-sd is echoing once (MA contribution %+.3f) and then fades." % (eps / max(s, 1e-9), ma)) if shock >= 1.0 else "Temporary-shock dynamics, but no sizeable recent shock (last innovation %+.1f sd)." % (eps / max(s, 1e-9))
    if tag == "white noise":
        return "No forecastable dynamics: this factor behaves like white noise."
    return "Weak or mixed dynamics: nothing actionable."


def run_pipeline(prices_df: pd.DataFrame, macro_df, fit_lgbm: bool = True, eval_days: int = None, steps: int = None) -> Dict:
    out = {"status": "ok", "universes": {}}
    first = True
    for name, tickers in config.UNIVERSES.items():
        p = FE.build_panel(prices_df, macro_df, tickers, name)
        if p is None:
            continue
        n, Ne = p["valid"].shape
        if first:
            out["last_data_date"] = str(p["dates"][-1].date()); first = False
        logger.info("📊 %s: %d ETFs, %d days, macro=%s" % (name, Ne, n, p["have_macro"]))
        r = E.run_walk_forward(p, eval_days=eval_days, steps=steps, fit_lgbm=fit_lgbm, log=logger.info)
        sm = E.summarize(p, r)
        v = E.verdict(sm)
        last = n - 1
        # final fit on all history
        lo = max(0, last - config.PCA_DAYS)
        X, Mk, _ = M.panel_arrays(p, lo, last - lo)
        p0 = M.init_params(X, Mk, config.D_LATENT, last)
        steps_ = config.STEPS if steps is None else steps
        pv, _ = M.train_es(p0, p, last - 1, steps_, 1.0, seed=last)
        filt = M.filter_panel(pv, p, 1.0)
        sd = M.pred_sd(pv)
        dyn = M.dynamics(pv, 1.0)
        W = np.asarray(pv["W"])
        yhat = filt["yhat"][last]
        silent = bool(np.abs(yhat).sum() <= 1e-12)
        gate_ok = E.gate_today(p, r["fraw"]["varma_vae"], last)
        qi = np.where(p["valid"][last])[0]
        z_last = p["Z"][last]
        sv = None
        tt = np.arange(max(1, last - config.ROLL_WINDOW + 1), last + 1)
        Zm = p["Z"]
        A = np.linalg.solve(Zm[tt - 1].T @ Zm[tt - 1] + config.VAR_RIDGE * np.eye(Ne), Zm[tt - 1].T @ Zm[tt]).T
        sv = A @ z_last
        t2 = np.arange(max(1, last - config.AR_WINDOW + 1), last + 1)
        rho = (Zm[t2] * Zm[t2 - 1]).sum(0) / np.maximum((Zm[t2 - 1] ** 2).sum(0), 1e-9)
        today = []
        for j in qi:
            today.append({"etf": p["etfs"][j], "score": _f(yhat[j] / sd[j]) if not silent else None, "mean": _f(yhat[j]) if not silent else None, "sd": _f(sd[j]),
                          "p_up": _f(norm.cdf(yhat[j] / sd[j])) if not silent else None, "roll_var": _f(sv[j]), "ar1": _f(rho[j] * z_last[j])})
        speaking = (not silent) and gate_ok
        key = "score" if speaking else "roll_var"
        today.sort(key=lambda x: -(x[key] if x[key] is not None else -9))
        picks = today[:config.TOP_N] if speaking else []
        factors = []
        for k in range(config.D_LATENT):
            tag = M.classify(float(dyn["a"][k]), float(dyn["b"][k]))
            order = np.argsort(-np.abs(W[:, k]))[:5]
            factors.append({"factor": k, "a": float(dyn["a"][k]), "b": float(dyn["b"][k]), "psi1": float(dyn["psi1"][k]), "s": float(dyn["s"][k]), "type": tag,
                            "level": float(filt["z"][last][k]), "last_innovation": float(filt["eps"][last][k]), "ar_part": float(filt["ar"][last][k]), "ma_part": float(filt["ma"][last][k]),
                            "reading": read_state(tag, float(filt["z"][last][k]), float(filt["eps"][last][k]), float(dyn["s"][k]), float(filt["ar"][last][k]), float(filt["ma"][last][k])),
                            "top_loadings": [{"etf": p["etfs"][i], "loading": float(W[i, k])} for i in order]})
        # process-change monitor: has the model's one-step predictive likelihood deteriorated recently?
        pll = filt["pred_ll"] / np.maximum(filt["nobs"], 1.0)
        okd = filt["nobs"] > 0
        rec, base = pll[max(0, last - 60):last + 1][okd[max(0, last - 60):last + 1]], pll[max(0, last - 310):max(1, last - 60)][okd[max(0, last - 310):max(1, last - 60)]]
        zc = float((rec.mean() - base.mean()) / (base.std(ddof=1) / np.sqrt(len(rec)))) if len(rec) > 20 and len(base) > 50 and base.std(ddof=1) > 0 else None
        step = 5
        idx = np.arange(max(0, last - 750), last + 1, step)
        roll60 = pd.Series(np.where(okd, pll, np.nan)).rolling(60, min_periods=30).mean().values
        monitor = {"z_recent_vs_trailing": zc, "dates": [str(p["dates"][i].date()) for i in idx], "rolling_ll": [_f(roll60[i]) for i in idx]}
        days = r["days"]
        ser = {"dates": [str(p["dates"][d].date()) for d in days[::config.SERIES_STEP]]}
        for k in ("varma_vae", "var_vae", "roll_var", "ar1", "momentum"):
            scr = r["scores"].get(k)
            if scr is None:
                continue
            _, nt = E.topn_series(scr, p["ret_next"])
            if k in E.LATENT:
                nt = np.where(~r["active"][k] & np.isfinite(nt), 0.0, nt)
            ser[k] = [float(x) * 100 for x in np.cumsum(np.nan_to_num(nt[days]))[::config.SERIES_STEP]]
        out["universes"][name] = {"n_etfs": Ne, "have_macro": p["have_macro"], "window": [str(p["dates"][r["window"][0]].date()), str(p["dates"][r["window"][1] - 1].date())],
                                  "summary": sm, "verdict": v, "model_silent": silent, "gate_ok": bool(gate_ok), "speaking": bool(speaking), "picks": picks, "fallback_picks": [x["etf"] for x in sorted(today, key=lambda x: -(x["roll_var"] if x["roll_var"] is not None else -9))[:config.TOP_N]],
                                  "today": today, "factors": factors, "snapshots": r["snapshots"], "monitor": monitor, "series": ser}
        logger.info("  %s: varma_vae IC %.4f (t %.2f, active %.0f%%) | best competitor %s | vs best dIC %.4f (t %.2f) | MA term dIC %.4f (t %.2f) | %s" % (name, sm["methods"]["varma_vae"]["ic_mean"], sm["methods"]["varma_vae"]["ic_t"],
                    100 * sm["methods"]["varma_vae"]["active_share"], sm["best_competitor"], sm["paired"][sm["best_competitor"]]["d_ic"], sm["paired"][sm["best_competitor"]]["t"], sm["paired"]["var_vae"]["d_ic"], sm["paired"]["var_vae"]["t"], v["verdict"]))
    return _clean(out)


def run_trainer(prices_loader=None, push: bool = True) -> Dict:
    check_versions()
    logger.info("🔄 Loading data...")
    try:
        if prices_loader is None:
            from data_manager import load_master_data, validate_data
            prices_df, macro_df = load_master_data()
            validate_data(prices_df, macro_df)
        else:
            prices_df, macro_df = prices_loader()
    except Exception as e:
        import traceback
        logger.error(f"Failed to load data: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return {}
    results = run_pipeline(prices_df, macro_df)
    results.update({"run_date": datetime.now().strftime("%Y-%m-%d"), "algorithm": "VARMA-VAE",
                    "settings": {"eval_years": config.EVAL_YEARS, "refit_days": config.REFIT_DAYS, "latent_dim": config.D_LATENT, "steps": config.STEPS, "val_len": config.VAL_LEN,
                                 "recency_half_life": config.RECENCY_HALF_LIFE, "gate_window": config.GATE_WINDOW, "cost_bps": config.TRADING_COST_BPS}})
    vpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_results.json")
    if os.path.exists(vpath):
        try:
            results["validation"] = json.load(open(vpath))
        except Exception:
            pass
    out = f"varma_results_{results['run_date']}.json"
    with open(out, "w") as f:
        json.dump(results, f, separators=(",", ":"), default=str)
    logger.info(f"💾 Saved: {out}")
    if push:
        try:
            from push_results import upload_results
            upload_results(out, hf_token=config.HF_TOKEN)
        except Exception as e:
            logger.warning(f"Could not upload results: {e}")
    return results


if __name__ == "__main__":
    out = run_trainer()
    if not out:
        logger.error("Run produced no results.")
        sys.exit(1)
