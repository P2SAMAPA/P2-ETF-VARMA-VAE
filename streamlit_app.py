import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import glob
import os
import plotly.graph_objects as go

st.set_page_config(page_title="P2 VARMA-VAE", page_icon="🌀", layout="wide", initial_sidebar_state="collapsed")

PRIMARY = "#7c3aed"
INK = "#0f172a"
SUBTLE = "#64748b"
CARD_BORDER = "#e2e8f0"
PAGE_BG = "#f8fafc"
VCOL = {"Supported": "#16a34a", "Suggestive": "#d97706", "Not supported": "#dc2626", "Not enough data": "#64748b"}

CSS = """
<style>
    .stApp { background-color: __BG__; }
    #MainMenu, footer {visibility: hidden;}
    .app-title { font-size: 1.9rem; font-weight: 800; color: __INK__; margin: 0; }
    .app-subtitle { color: __SUB__; font-size: 0.95rem; margin-bottom: 1.1rem; }
    .banner { background: #ffffff; border: 1px solid __BD__; border-left: 6px solid var(--accent); border-radius: 10px;
        padding: 0.8rem 1.1rem; font-size: 0.92rem; color: __INK__; margin: 0.4rem 0 0.8rem 0; }
    .pick-card { background: #ffffff; border: 1px solid __BD__; border-radius: 14px; padding: 1rem 1.2rem; text-align: center; }
    .pick-rank { font-size: 0.72rem; color: __SUB__; text-transform: uppercase; letter-spacing: 0.05em; }
    .pick-ticker { font-size: 1.8rem; font-weight: 800; color: __INK__; }
    .pick-sub { font-size: 0.78rem; color: __SUB__; }
    .note { font-size: 0.82rem; color: __SUB__; margin: 0.4rem 0 0.9rem 0; }
    .factor { background: #ffffff; border: 1px solid __BD__; border-radius: 12px; padding: 0.7rem 1rem; margin-bottom: 0.5rem; font-size: 0.9rem; color: __INK__; }
    div[data-testid="stDataFrame"] { border: 1px solid __BD__; border-radius: 10px; overflow: hidden; }
</style>
"""
st.markdown(CSS.replace("__BG__", PAGE_BG).replace("__INK__", INK).replace("__SUB__", SUBTLE).replace("__BD__", CARD_BORDER), unsafe_allow_html=True)

RESULTS_REPO = "P2SAMAPA/p2-etf-varma-vae-results"


def _latest(repo_id):
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(repo_id, repo_type="dataset")
        names = sorted(f for f in files if f.startswith("varma_results_") and f.endswith(".json"))
        return (names[-1], None) if names else (None, "No varma_results_*.json files found in " + repo_id + ".")
    except Exception as e:
        return None, "Could not list files in " + repo_id + ": " + str(e)


@st.cache_data(show_spinner="Loading results...")
def load_data(_k=""):
    notes = []
    local = glob.glob("varma_results_*.json")
    if local:
        f = sorted(local)[-1]
        try:
            return json.load(open(f)), ["Loaded local file: " + f]
        except Exception as e:
            notes.append("Could not parse " + f + ": " + str(e))
    name, err = _latest(RESULTS_REPO)
    if err:
        notes.append(err)
    else:
        try:
            h = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
            r = requests.get("https://huggingface.co/datasets/" + RESULTS_REPO + "/resolve/main/" + name, headers=h, timeout=30)
            if r.status_code == 200:
                return r.json(), ["Loaded from HF dataset: " + name]
            notes.append("Fetching " + name + " returned HTTP " + str(r.status_code) + ".")
        except Exception as e:
            notes.append("Fetching " + name + " failed: " + str(e))
    return None, notes


def fnum(x, fmt="%.2f", na="n/a"):
    return na if x is None else fmt % x


def render_today(name, u):
    v = u["verdict"]
    st.markdown('<div class="banner" style="--accent: ' + VCOL.get(v["verdict"], "#64748b") + ';"><b>' + name.replace("_", " ").title() + ': ' + v["verdict"] + '.</b> ' + str(v.get("reason", "")) + '</div>', unsafe_allow_html=True)
    picks = u.get("picks", [])
    if picks:
        cols = st.columns(len(picks))
        for i, (c, p) in enumerate(zip(cols, picks)):
            with c:
                st.markdown('<div class="pick-card"><div class="pick-rank">#' + str(i + 1) + '</div><div class="pick-ticker">' + p["etf"] + '</div><div class="pick-sub">P(up) ' + fnum(p.get("p_up"), "%.2f") + ' | score ' + fnum(p.get("score"), "%+.3f") + '</div></div>', unsafe_allow_html=True)
    else:
        why = "the model found no forecastable dynamics (it abstains)" if u.get("model_silent") else "its performance gate is closed: its own recent out-of-sample forecasts did worse than a zero forecast"
        st.info("No pick today: " + why + ". For reference the ridge VAR (no latent structure) ranks: " + ", ".join(u.get("fallback_picks", [])) + ".")
    st.markdown("###### What the latent state says")
    for f in u.get("factors", []):
        st.markdown('<div class="factor"><b>Factor ' + str(f["factor"] + 1) + ' — ' + f["type"] + '</b> (a ' + fnum(f["a"], "%+.2f") + ', b ' + fnum(f["b"], "%+.2f") + ', a+b ' + fnum(f["psi1"], "%+.2f") + ') | top loadings: '
                    + ", ".join(l["etf"] for l in f["top_loadings"][:4]) + '<br>' + f["reading"] + ' <span style="color:' + SUBTLE + ';">AR part ' + fnum(f["ar_part"], "%+.3f") + ', MA part ' + fnum(f["ma_part"], "%+.3f") + '</span></div>', unsafe_allow_html=True)
    today = pd.DataFrame(u.get("today", []))
    if not today.empty:
        today = today.rename(columns={"etf": "ETF", "score": "VARMA-VAE score", "mean": "Expected move", "sd": "Predictive sd", "p_up": "P(up)", "roll_var": "Ridge VAR", "ar1": "AR(1)"})
        with st.expander("All " + str(len(today)) + " ETFs: forecasts by method"):
            st.dataframe(today.style.format({c: "{:+.4f}" for c in today.columns if c not in ("ETF", "P(up)")} | {"P(up)": "{:.3f}"}, na_rep="—"), use_container_width=True, hide_index=True)


def render_dynamics(data):
    st.markdown('<div class="note">Each latent factor is its own ARMA(1,1): <b>a</b> is its autoregressive memory, <b>b</b> its moving-average response to the previous innovation, and <b>a+b</b> the day-after response to a shock. '
                'Reading: a above 0.5 is a <i>persistent move</i>; a small with a+b positive is a <i>temporary shock</i> that echoes once; a+b negative is a <i>shock that reverses</i>; both near zero is white noise. '
                'Validation shows the type is recovered reliably but the MA magnitude is attenuated (about two thirds of the truth) and a and b can trade off.</div>', unsafe_allow_html=True)
    names = list(data["universes"].keys())
    pick = st.selectbox("Universe", names, index=len(names) - 1)
    u = data["universes"][pick]
    snaps = u.get("snapshots", {}).get("varma_vae", [])
    if snaps:
        rows = []
        for s_ in snaps:
            k = int(np.argmax(np.abs(s_["psi1"])))
            rows.append({"Refit date": s_["date"], "Strongest factor": k + 1, "a": s_["a"][k], "b": s_["b"][k], "a+b": s_["psi1"][k], "Innovation sd": s_["s"][k], "Early-stop step": s_["best_step"]})
        st.markdown("**Has the process changed? Dynamics at each walk-forward refit** (a refit with early-stop step 0 means nothing beat a zero forecast, so a = b = 0)")
        st.dataframe(pd.DataFrame(rows).style.format({"a": "{:+.2f}", "b": "{:+.2f}", "a+b": "{:+.2f}", "Innovation sd": "{:.2f}"}), use_container_width=True, hide_index=True)
    mon = u.get("monitor", {})
    if mon.get("dates"):
        zc = mon.get("z_recent_vs_trailing")
        st.markdown("**Process-change monitor** — the model's rolling 60-day one-step predictive likelihood per observation. Recent vs trailing z-score: **" + fnum(zc, "%+.2f") + "** (a large negative value means the model has recently fit worse than usual).")
        fig = go.Figure(go.Scatter(x=mon["dates"], y=mon["rolling_ll"], mode="lines", line=dict(color=PRIMARY, width=1.5)))
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white", yaxis=dict(title="Rolling predictive log-lik / obs", gridcolor="#eef2f7"), xaxis=dict(gridcolor="#eef2f7"))
        st.plotly_chart(fig, use_container_width=True, key="mon_" + pick)
    fac = pd.DataFrame([{"Factor": f["factor"] + 1, "Type": f["type"], "a": f["a"], "b": f["b"], "a+b": f["psi1"], "Innovation sd": f["s"], "Level": f["level"], "Last innovation": f["last_innovation"], "Top loadings": ", ".join(l["etf"] for l in f["top_loadings"])} for f in u["factors"]])
    st.dataframe(fac.style.format({c: "{:+.2f}" for c in ("a", "b", "a+b", "Level", "Last innovation")} | {"Innovation sd": "{:.2f}"}), use_container_width=True, hide_index=True)


def render_evidence(name, u):
    sm = u["summary"]
    st.markdown("**" + name.replace("_", " ").title() + "** — walk-forward " + u["window"][0] + " to " + u["window"][1] + " (best competitor: " + str(sm.get("best_competitor")) + ")")
    rows = [{"Method": k, "IC": x["ic_mean"], "t": x["ic_t"], "Top-3 gross bps/day": x["gross_bps"], "Top-3 net bps/day": x["net_bps"], "Active days": x["active_share"]} for k, x in sm["methods"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({"IC": "{:+.4f}", "t": "{:+.2f}", "Top-3 gross bps/day": "{:+.1f}", "Top-3 net bps/day": "{:+.1f}", "Active days": "{:.0%}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
    pr = [{"varma_vae minus": k, "IC difference": x["d_ic"], "paired t": x["t"], "net bps/day difference": x["d_net_bps"]} for k, x in sm["paired"].items()]
    st.dataframe(pd.DataFrame(pr).style.format({"IC difference": "{:+.4f}", "paired t": "{:+.2f}", "net bps/day difference": "{:+.2f}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
    cr = sm.get("crps", {})
    if cr:
        crows = [{"Model": k, "CRPS skill vs same spread, no dynamics": x["skill"], "paired t": x["t"], "Mean CRPS (model)": x["crps_model"], "Mean CRPS (zero mean)": x["crps_zero"]} for k, x in cr.items()]
        st.markdown("**Probabilistic accuracy** (the dimension the cited paper reports): CRPS of the Gaussian predictive against the same spread with no dynamics, on vol-scaled next-day returns")
        st.dataframe(pd.DataFrame(crows).style.format({"CRPS skill vs same spread, no dynamics": "{:+.4f}", "paired t": "{:+.2f}", "Mean CRPS (model)": "{:.5f}", "Mean CRPS (zero mean)": "{:.5f}"}), use_container_width=True, hide_index=True)
    st.caption("'varma_vae' is the engine's policy (with the performance gate); 'varma_raw' is the same forecasts without the gate; 'var_vae' is the same model with B fixed at 0, so 'varma_vae minus var_vae' isolates the moving-average term. "
               "Latent models abstain when they find nothing (counted as IC 0, no trade); 'Active days' is the share on which they spoke.")
    ser = u.get("series", {})
    if ser.get("dates"):
        fig = go.Figure()
        for k, col in (("varma_vae", PRIMARY), ("var_vae", "#6366f1"), ("roll_var", "#f59e0b"), ("ar1", "#94a3b8"), ("momentum", "#dc2626")):
            if k in ser:
                fig.add_trace(go.Scatter(x=ser["dates"], y=ser[k], mode="lines", name=k, line=dict(color=col, width=2 if k == "varma_vae" else 1.3)))
        fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified", yaxis=dict(title="Cumulative net top-3 vs universe (%)", gridcolor="#eef2f7"),
                          xaxis=dict(gridcolor="#eef2f7"), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True, key="cum_" + name)


def render_validation(data):
    v = data.get("validation")
    if not v:
        st.info("No validation_results.json shipped with this run.")
        return
    st.markdown('<div class="note">Synthetic ETF markets with a known latent VARMA(1,1), each calibrated so about 3% of return variance is forecastable; ' + str(v.get("seeds_per_world")) + ' seeds each, through the same walk-forward, early stopping, performance gate '
                'and verdict code as real data.</div>', unsafe_allow_html=True)
    rows = []
    for w in v["worlds"]:
        m, p, rc = w["methods"], w["paired"], w["recovery"]
        rows.append({"World": w["world"], "True behaviour": w["true_type"], "Verdicts": json.dumps(w["verdicts"]), "VARMA-VAE IC": m["varma_vae"]["ic_mean"], "Active": m["varma_vae"]["active_share"], "VAR-VAE IC (b=0)": m["var_vae"]["ic_mean"],
                     "MA term dIC": p["var_vae"]["d_ic"], "CRPS skill": w.get("crps", {}).get("varma_vae", {}).get("skill"), "AR(1) IC": m["ar1"]["ic_mean"], "Ridge VAR IC": m["roll_var"]["ic_mean"], "Recovered a": rc["a"], "Recovered b": rc["b"], "Type correct": rc["share_correct"]})
    st.dataframe(pd.DataFrame(rows).style.format({"VARMA-VAE IC": "{:+.4f}", "VAR-VAE IC (b=0)": "{:+.4f}", "MA term dIC": "{:+.4f}", "CRPS skill": "{:+.4f}", "AR(1) IC": "{:+.4f}", "Ridge VAR IC": "{:+.4f}", "Active": "{:.0%}", "Recovered a": "{:+.2f}", "Recovered b": "{:+.2f}", "Type correct": "{:.0%}"}, na_rep="n/a"), use_container_width=True, hide_index=True)


def main():
    if "kb" not in st.session_state:
        st.session_state.kb = 0
    a, b = st.columns([5, 1])
    with a:
        st.markdown('<div class="app-title">🌀 P2 VARMA-VAE</div>', unsafe_allow_html=True)
        st.markdown('<div class="app-subtitle">Variational latent VARMA dynamics: persistent moves, temporary shocks, reversals and process changes, read from a latent ETF state.</div>', unsafe_allow_html=True)
    with b:
        if st.button("🔄 Refresh data", use_container_width=True):
            st.cache_data.clear(); st.session_state.kb += 1; st.rerun()
    data, notes = load_data(str(st.session_state.kb))
    if not data:
        st.error("No results found.")
        with st.expander("Why? (click for details)", expanded=True):
            for n in notes or ["No diagnostic information was returned."]:
                st.write("• " + n)
        return
    st.caption("🕒 Results generated: **" + str(data.get("run_date", "Unknown")) + "** | data through " + str(data.get("last_data_date")))
    if data.get("status") != "ok":
        st.warning(str(data.get("message", "The run did not produce a ranking."))); return
    t1, t2, t3, t4 = st.tabs(["🎯 Today", "🌀 Dynamics", "📊 Evidence", "🧪 Validation"])
    with t1:
        for name, u in data["universes"].items():
            render_today(name, u)
    with t2:
        render_dynamics(data)
    with t3:
        for name, u in data["universes"].items():
            render_evidence(name, u)
    with t4:
        render_validation(data)


if __name__ == "__main__":
    main()
