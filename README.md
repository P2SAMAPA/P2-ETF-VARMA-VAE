# P2-ETF-VARMA-VAE — Variational Latent VARMA Dynamics

ETF returns are decoded from a low-dimensional latent state whose evolution is a **VARMA(1,1)** process: `z_t = A z_{t-1} + B ε_{t-1} + ε_t`. An amortized encoder infers the latent state; the
next-day forecast is a closed-form Gaussian whose mean is `W (A z_t + B ε_t)`, with the **autoregressive and moving-average contributions reported separately**.
Each latent factor is its own ARMA(1,1) (A = diag(a), B = diag(b)), so its behaviour can be read off:

| reading | dynamics |
|---|---|
| persistent move | a above 0.5 |
| temporary shock that echoes once and fades | a small, a + b > 0.1 |
| shock that reverses | a + b < −0.1 |
| no forecastable structure | a and b both below 0.1 |
| change in the return-generating process | (a, b) drifting across refits; a process-change monitor on the predictive likelihood |

## The cited paper
Leushuis, **"VARMA-VAE: Stochastic variational forecasting of time series"**, *Knowledge-Based Systems* vol. 351 (2026) 116806, published 9 Oct 2026 — **verified**. Things to know:
it is a short communication; it uses linear VARMA(1,1) dynamics in the VAE latent space with a closed-form Gaussian predictive whose variance splits additively into AR and MA parts; it is evaluated on
**non-financial** series (Tesla trading *volume*, electric production, NOx emissions); and its gains are **probabilistic (CRPS)**, while it only **matches** the baselines on point-forecast accuracy (MSE, QLIKE).
It builds on the same author's VAR-VAE (*Information Sciences* vol. 713, 2025); the VAR-VAE ablation (B = 0) is replicated here as `var_vae` to isolate the moving-average term.

## Method
* **Latent model** (`model.py`, JAX): decoder `x_t = W z_t + v_t`; prior mean `m_t = a ⊙ z_{t-1} + b ⊙ ε_{t-1}`; encoder = the **exact conditional Gaussian posterior** (recomputed from the current parameters at every step; tested against an independent
  calculation to 1e-7) **plus a learned correction network** that starts at zero. Training maximizes the ELBO plus the **exact one-step predictive likelihood** (Woodbury identity; tested against a direct multivariate normal to 1e-6).
* **Loadings and noise come from a PCA of the past and are frozen**; the dynamics (a, b, innovation scale) and the encoder correction are trained with **early stopping** on the last 126 days. Training windows are drawn with a **recency half-life of 400 days**.
* **Performance gate** (causal): the model abstains when its own *realized* out-of-sample forecasts over the last 120 days did worse than a zero forecast. It also abstains whenever early stopping finds nothing better than zero.
* **Controls on identical rows** (the verdict compares with the best): `var_vae` (B = 0), a ridge VAR on the last 60 days, per-ETF AR(1) on the last 250 days, and the feature-based rolling ridge / fixed ridge / LightGBM / momentum of the earlier engines.
* **Reporting**: ranking skill (rank IC, top-3 net of 15 bps round trip) and **probabilistic skill (CRPS** against the same predictive spread with no dynamics), plus the latent state, a plain-language reading of each factor and the process-change monitor.

## Bugs and design problems found by testing
1. **Training everything by SGD made the held-out likelihood worse** (−0.002 per observation); with loadings and noise frozen at the PCA solution it improved steadily and recovered a = 0.90 against a true 0.9. (The same lesson as in the switching-SSM engine.)
2. **Stale encoder gain**: replaced by recomputing the exact posterior from the current parameters inside every step.
3. **My first synthetic worlds were mis-calibrated**: the amplitude was set on the persistent case for every world, leaving the reversal and transient worlds ~12× less forecastable than intended (0.25% rather than 3%), so nothing could be learned there. Each world is now calibrated to its own 3% forecastable share.
4. **Process change**: with uniform training windows the model abstained completely after a regime switch; recency weighting alone made it wrong (IC −0.017); the causal performance gate turned that into a small gain. The change case is still not solved (below).
5. An IC of 0/0 = NaN for a model whose forecasts are exactly zero; handled as abstention.

## Validation (synthetic markets with a known latent VARMA(1,1); each world calibrated to ~3% forecastable variance; 4 seeds, 1,400 days, 500 evaluated; same code path as real data)
| world | verdicts | VARMA-VAE IC (active) | VAR-VAE (B=0) | AR(1) / ridge VAR | MA term dIC (mean t) | CRPS skill | recovered (a, b) | type read correctly |
|---|---|---|---|---|---|---|---|---|
| null | NS ×4 | +0.001 (10%) | +0.002 | −0.013 / −0.006 | −0.001 (−0.4) | 0.0000 | (−0.01, −0.01) | 4/4 |
| persistent (a=0.9) | NS ×4 | +0.101 (100%) | +0.101 | +0.004 / +0.013 | +0.000 (0.1) | +0.0079 (t 6.6) | (+0.78, −0.31) | 4/4 |
| transient (b=+0.6) | NS ×2, Sugg ×1, Supp ×1 | +0.088 (99%) | +0.083 | +0.018 / +0.012 | +0.005 (0.7) | +0.0070 (t 4.6) | (+0.03, +0.32) | 4/4 |
| reversal (b=−0.6) | NS ×3, Sugg ×1 | +0.086 (99%) | +0.077 | +0.031 / +0.012 | +0.009 (1.0) | +0.0073 (t 4.2) | (−0.03, −0.36) | 4/4 |
| change (reversal → persistent) | NS ×4 | −0.000 (0%) | +0.006 | +0.008 / +0.015 | −0.006 (−1.1) | −0.0002 | (−0.02, 0.00) | 0/4 |

What this says:
* **The latent model reads the type of dynamics correctly** whenever there is something to read, and says nothing when there isn't (null: white noise, abstains ~90% of days, IC 0).
* **It beats the classical return-based controls by a wide margin** (e.g. +0.055 to +0.096 IC over AR(1)), because it pools the signal across all ETFs through shared factors.
* **The moving-average term adds little**: +0.005 to +0.009 IC (not significant at this sample size) where b is truly nonzero and nothing where it is zero. Most of the value is in the latent factor structure, which the B = 0 ablation also has — which is why most verdicts are "Not supported": `var_vae` is a near-equal competitor.
* **MA magnitudes are attenuated** (≈ 0.33 against a true 0.6) and a and b trade off (persistent world: b = −0.31 for a true 0). Trust the *type*, not the exact b.
* **The change case is not solved.** After a regime switch the model abstains (IC 0, classified white noise); the performance gate prevents harm (ungated IC −0.021) but adds no forecast value.
* The probabilistic (CRPS) gains are small in absolute size (about 0.7%) but strongly significant where there is structure — the same pattern the paper reports for its datasets, which gives no evidence about ETFs.

## Verdict (walk-forward period)
Supported = IC t ≥ 1.65 **and** beats the **best** competitor (paired t ≥ 1.65) **and** the daily top-3 pays after costs; Suggestive = IC t ≥ 1 and beats it with t ≥ 1; otherwise Not supported.
Days on which the model is silent or gated count as IC 0, no trade; the active share is reported.

## Limits and what is not verified
* **Not run on real data.** Runtime was measured at production scale on synthetic prices: 52 s for the largest universe (43 ETFs, 4,900 days, five refits of two latent models plus all competitors), about 2 minutes for all three.
* **Diagonal A and B**, not the full VARMA matrices of the spec: each factor is its own ARMA(1,1), chosen for readability. Full matrices would let factors interact; that is untested here.
* The "VAE" is the exact conditional posterior plus a learned correction; because the model is conditionally linear-Gaussian, a classical Kalman-filter control with the same VARMA state would likely do as well. **No such control was built.**
* Loadings are fixed at a PCA solution, so a predictable direction that is *not* a leading principal direction cannot be picked up. The recency half-life (400 days), gate window (120) and early-stopping settings were chosen on the synthetic worlds only.
* Daily ETF returns are far closer to white noise than the synthetic worlds; the most likely outcome on real data is a silent or near-silent model.

## Files
`config.py` · `features.py` (panel) · `model.py` (JAX model, training, filtering, readings) · `evaluate.py` (walk-forward, controls, gate, CRPS, verdict) · `simworld.py` · `validation.py` · `trainer.py` · `streamlit_app.py` ·
`validation_results.json` · `.github/workflows/daily_run.yml`. Every module carries a `CODE_VERSION`; `trainer.py` refuses a mixed set — **replace all files together**.

Run: `python trainer.py` (needs `HF_TOKEN`; results go to `P2SAMAPA/p2-etf-varma-vae-results`). Not financial advice.
