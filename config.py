"""
config.py  —  Configuration for P2 VARMA-VAE

Variational latent VARMA(1,1) dynamics. ETF returns x_t (vol-scaled, E of them) are decoded from a low-dimensional latent state z_t,
x_t = W z_t + v_t, and the latent state follows a VARMA(1,1) process:
        z_t = A z_{t-1} + B eps_{t-1} + eps_t ,   eps_t ~ N(0, S)
with A = diag(a) (autoregressive), B = diag(b) (moving average): each latent factor is its own ARMA(1,1), so its behaviour is readable:
        a near 1            a PERSISTENT move
        a small, a+b > 0    a TEMPORARY shock that echoes once and fades
        a+b < 0             a shock that REVERSES
        (a, b) drifting      a CHANGE in the return-generating process
An amortized encoder produces the posterior of z_t (starting from the exact conditional Gaussian posterior, plus a learned correction); training
maximizes the ELBO plus the exact one-step predictive likelihood. The next-day forecast is closed-form Gaussian: mean W (A z_t + B eps_t), and the
AR and MA contributions to it are reported separately.

Foundation: Leushuis, "VARMA-VAE: Stochastic variational forecasting of time series", Knowledge-Based Systems 351 (2026) 116806 — a short
communication evaluated on non-financial series (Tesla trading volume, electric production, NOx emissions), reporting CRPS gains over deterministic
baselines while MATCHING MSE/QLIKE point accuracy. Gains in the distribution are not gains in the ranking this engine is judged on. It builds on the
VAR-VAE (Information Sciences 713, 2025); the VAR-VAE ablation (B = 0) is replicated here to isolate the moving-average term.
"""

import os

HF_TOKEN = os.environ.get("HF_TOKEN")
DATA_REPO = "P2SAMAPA/fi-etf-macro-signal-master-data"
RESULTS_REPO = "P2SAMAPA/p2-etf-varma-vae-results"

UNIVERSES = {
    "FI_COMMODITIES": ["TLT", "VCIT", "LQD", "HYG", "VNQ", "GLD", "SLV"],
    "EQUITY_SECTORS": ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI", "VUG", "VTV", "SPYG", "QUAL", "IWR", "VO", "VB", "VIG", "VEA", "VGT", "VDE", "XLC", "IBB", "XLY", "XLP", "XLU", "GDX", "XME", "IWF", "XSD", "SOXX", "SMH", "URA", "XBI", "IWM", "IWD", "IWO", "XLB", "XLRE"],
    "COMBINED": ["TLT", "VCIT", "LQD", "HYG", "VNQ", "GLD", "SLV", "SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI", "VUG", "VTV", "SPYG", "QUAL", "IWR", "VO", "VB", "VIG", "VEA", "VGT", "VDE", "XLC", "IBB", "XLY", "XLP", "XLU", "GDX", "XME", "IWF", "XSD", "SOXX", "SMH", "URA", "XBI", "IWM", "IWD", "IWO", "XLB", "XLRE"],
}
MIN_UNIVERSE = 6
TOP_N = 3
TRADING_COST_BPS = 15

# Panel construction (shared with the earlier engines: 13 features for the feature-based competitors, conditions, vol-scaled returns Z)
F_MAX = 16
N_FEAT = 13
VOL_WINDOW = 63
BETA_WINDOW = 60
MACRO_Z_WINDOW = 60
MACRO_COLS = ["VIX", "T10Y2Y", "DXY"]
MIN_ETFS_PER_DAY = 6
U_DIM = 11
CORR_WINDOW = 20
E_MAX = 44
Z_CLIP = 6.0

# Model
D_LATENT = 4                 # latent factors (each an ARMA(1,1))
D_HID = 24                   # width of the encoder's correction network
T_WIN = 64                   # training window length (days)
BURN = 16                    # warm-up steps in each window that carry no loss
BATCH = 16
STEPS = 300                  # maximum steps per refit (early-stopped on held-out predictive likelihood)
VAL_LEN = 126                # days before each refit held out for early stopping
LR = 1e-2
GRAD_CLIP = 1.0
PRED_WEIGHT = 1.0            # weight of the exact one-step predictive likelihood next to the ELBO
GATE_WINDOW = 120            # performance gate: abstain if the last GATE_WINDOW realized out-of-sample forecasts did worse than a zero forecast
GATE_MIN = 60                # fewer realized forecasts than this: no evidence either way, no gating
PCA_DAYS = 1500              # days used for the PCA initialization of the loadings
RECENCY_HALF_LIFE = 400      # training windows are drawn with weight halving every 400 days of age (None = uniform)

# Competitors
ROLL_WINDOW = 60
ROLL_RIDGE_ALPHA = 100.0
RIDGE_ALPHA = 100.0
VAR_RIDGE = 5.0              # ridge VAR on the last ROLL_WINDOW days
AR_WINDOW = 250              # per-ETF AR(1) coefficient from the last AR_WINDOW days
LGBM_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=200,
                   subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=2)

# Walk-forward evaluation
EVAL_YEARS = 5.0
REFIT_DAYS = 252
MIN_HISTORY_DAYS = 756

# Reading the latent dynamics (descriptive thresholds)
PERSISTENT_A = 0.5
PSI_THRESHOLD = 0.1          # |a + b| above this is a non-trivial lag-1 response to an innovation
WHITE_THRESHOLD = 0.1        # |a| and |b| both below this: the factor is (nearly) white noise

# Verdict: Supported = IC t >= 1.65 AND beats the BEST competitor (paired t >= 1.65) AND the daily top-3 pays after costs;
# Suggestive = IC t >= 1 and beats the best competitor with t >= 1; otherwise Not supported.
IC_T_SUPPORTED = 1.65
IC_T_SUGGESTIVE = 1.0
SERIES_STEP = 3

CODE_VERSION = "2026-12-05.1"      # a LITERAL in every module: if any file is from another release, trainer.py names it
