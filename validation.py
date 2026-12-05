"""
validation.py  —  Does the pipeline recognize the four behaviours, stay quiet when there is nothing, and does the moving-average term add anything?

Synthetic ETF markets with a KNOWN latent VARMA(1,1) (simworld.py: null / persistent / transient / reversal / change), several seeds each, through the SAME
walk-forward, early stopping, performance gate and verdict code as real data. Reported: forecast IC of every method and the share of days the latent models
speak; the paired gain of the VARMA model over its own B = 0 ablation (the moving-average term) and over the classical competitors; and how often the recovered
dynamics of the factor that carries the signal are classified correctly.

    python validation.py <seeds> <world 0-4> [<world> ...]    # saves validation_world_<i>.json
    python validation.py <seeds> merge                         # -> validation_results.json
"""

import sys
import json
import time
import numpy as np

import config
import model as M
import simworld as S
import evaluate as E

WORLDS = ["null", "persistent", "transient", "reversal", "change"]
TRUE_TYPE = {"null": "white noise", "persistent": "persistent move", "transient": "temporary shock (echoes then fades)", "reversal": "shock that reverses", "change": "persistent move"}
N_DAYS, EVAL_DAYS = 1400, 500


def one_run(kind, seed):
    P = S.make_world(kind, n=N_DAYS, seed=seed)
    r = E.run_walk_forward(P, eval_days=EVAL_DAYS, fit_lgbm=True)
    sm = E.summarize(P, r)
    p, ma = r["models"]["varma_vae"]
    W = np.asarray(p["W"]); w0 = P["true_w0"]
    cos = np.abs(W.T @ w0) / (np.linalg.norm(W, axis=0) * np.linalg.norm(w0)); k = int(np.argmax(cos))
    dyn = M.dynamics(p, ma)
    a, b = float(dyn["a"][k]), float(dyn["b"][k])
    return {"seed": seed, "methods": sm["methods"], "paired": sm["paired"], "crps": sm["crps"], "best": sm["best_competitor"], "verdict": E.verdict(sm)["verdict"],
            "a": a, "b": b, "psi1": a + b, "cos": float(cos[k]), "type": M.classify(a, b), "correct": M.classify(a, b) == TRUE_TYPE[kind]}


def run_world(i, seeds):
    kind = WORLDS[i]
    runs = [one_run(kind, 100 + s) for s in range(seeds)]
    w = {"world": kind, "n_runs": seeds, "true_type": TRUE_TYPE[kind], "verdicts": {}, "methods": {}, "paired": {}}
    for r in runs:
        w["verdicts"][r["verdict"]] = w["verdicts"].get(r["verdict"], 0) + 1
    for k in runs[0]["methods"]:
        w["methods"][k] = {m: float(np.mean([r["methods"][k][m] for r in runs])) for m in ("ic_mean", "ic_t", "net_bps", "active_share")}
    for k in runs[0]["paired"]:
        ts = [r["paired"][k]["t"] for r in runs]
        w["paired"][k] = {"d_ic": float(np.mean([r["paired"][k]["d_ic"] for r in runs])), "mean_t": float(np.mean(ts)), "share_positive": float(np.mean([r["paired"][k]["d_ic"] > 0 for r in runs]))}
    w["crps"] = {k: {"skill": float(np.mean([r["crps"][k]["skill"] for r in runs])), "t": float(np.mean([r["crps"][k]["t"] for r in runs]))} for k in ("varma_vae", "var_vae")}
    w["recovery"] = {"a": float(np.mean([r["a"] for r in runs])), "b": float(np.mean([r["b"] for r in runs])), "psi1": float(np.mean([r["psi1"] for r in runs])),
                     "cos": float(np.mean([r["cos"] for r in runs])), "types": [r["type"] for r in runs], "share_correct": float(np.mean([r["correct"] for r in runs]))}
    return w


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if len(sys.argv) > 2 and sys.argv[2] == "merge":
        out = {"seeds_per_world": seeds, "n_days": N_DAYS, "eval_days": EVAL_DAYS, "worlds": [json.load(open("validation_world_%d.json" % i)) for i in range(len(WORLDS))]}
        json.dump(out, open("validation_results.json", "w"), indent=1); print("merged -> validation_results.json")
    else:
        for i in [int(a) for a in sys.argv[2:]]:
            t0 = time.time()
            w = run_world(i, seeds); w["seconds"] = round(time.time() - t0)
            json.dump(w, open("validation_world_%d.json" % i, "w"), indent=1)
            m, p, rc = w["methods"], w["paired"], w["recovery"]
            print("%s (true: %s) %s in %ds" % (w["world"], w["true_type"], w["verdicts"], w["seconds"]), flush=True)
            print("   IC: " + " | ".join("%s %+.4f%s" % (k, v["ic_mean"], "" if v["active_share"] > 0.999 else " (act %.0f%%)" % (100 * v["active_share"])) for k, v in m.items()))
            print("   varma_vae minus var_vae (the MA term): dIC %+.4f (mean t %+.2f, positive in %.0f%% of runs) | minus ar1 %+.4f | minus roll_var %+.4f" % (p["var_vae"]["d_ic"], p["var_vae"]["mean_t"], 100 * p["var_vae"]["share_positive"], p["ar1"]["d_ic"], p["roll_var"]["d_ic"]))
            print("   CRPS skill vs the same spread with no dynamics: varma_vae %+.4f (mean t %+.2f) | var_vae %+.4f (mean t %+.2f)" % (w["crps"]["varma_vae"]["skill"], w["crps"]["varma_vae"]["t"], w["crps"]["var_vae"]["skill"], w["crps"]["var_vae"]["t"]))
            print("   recovered dynamics of the signal factor: a %+.2f b %+.2f psi1 %+.2f (loading cosine %.2f) | classified %s | correct in %.0f%% of runs" % (rc["a"], rc["b"], rc["psi1"], rc["cos"], rc["types"], 100 * rc["share_correct"]), flush=True)
