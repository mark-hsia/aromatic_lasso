"""Finish rule: stop proposing when the effect model has converged, the simulation cap is hit, or the pool is empty;
once all active runs are harvested, write final_report.md, create STOP, and email via an AA_FINISHED job."""
import time, numpy as np
from aa_common import p, cfg, log, sbatch
def _fc():
    f = dict(stable_rounds=3, coef_tol_frac=0.10, lobo_tol_frac=0.05, max_runs=60, require_interactions=False)
    f.update(cfg().get("finish", {})); return f
def record(state, models):
    m = models.get("effect"); h = state.setdefault("model_history", [])
    if not m: return
    if h and h[-1]["n_rows"] == m["n_rows"]: return
    h.append(dict(wake=state["wake"], n_rows=m["n_rows"], interactions=m["interactions"], surviving=sorted(m["surviving"]), coef=m["coef"], lobo=m["lobo_rmse"]))
def converged(state):
    f = _fc(); h = state.get("model_history", []); K = f["stable_rounds"]
    if len(h) < K + 1: return False, f"{len(h)} model rounds so far; stability check needs {K + 1}"
    w = h[-(K + 1):]
    if f["require_interactions"] and not all(x["interactions"] for x in w): return False, "interaction terms not yet admitted in all recent rounds"
    if len({tuple(x["surviving"]) for x in w}) > 1: return False, "surviving feature set still changing"
    for a, b in zip(w, w[1:]):
        for k in b["surviving"]:
            ca, cb = a["coef"].get(k, 0.0), b["coef"].get(k, 0.0)
            if abs(cb - ca) > f["coef_tol_frac"] * max(abs(ca), 1e-9): return False, f"coefficient {k} still moving ({ca:+.4f} -> {cb:+.4f})"
    lo = [x["lobo"] for x in w]
    if all(v is not None for v in lo) and min(lo[1:]) < lo[0] * (1 - f["lobo_tol_frac"]): return False, "leave-one-backbone-out error still improving"
    return True, f"stable for {K} rounds (surviving: {', '.join(w[-1]['surviving']) or 'none'})"
def check(state):
    f = _fc(); n = sum(r.get("campaign") not in ("cold_start",) for r in state["runs"].values())
    ok, why = converged(state)
    if ok and f.get("require_pair_model", True) and not state.get("pair_model_ok"): ok, why = False, "per-aromatic model stable; waiting for the pair (non-additivity) model to fit"
    state["convergence"] = f"{why} | agent simulations {n}/{f['max_runs']}"
    if ok: return f"converged: {why}"
    if n >= f["max_runs"]: return f"simulation cap reached ({n}/{f['max_runs']})"
    return None
def settled(state):
    return all(r["status"] in ("harvested", "failed") or (r["status"] == "analysis_failed" and r.get("afail", 0) >= 3) for r in state["runs"].values())
def pct(x):
    try: x = float(x); return f"{100 * x:+.1f}%" if np.isfinite(x) else "-"
    except (TypeError, ValueError): return "-"
def finalize(state, models, preds, refs, na):
    m = models.get("effect")
    L = [f"# Aromatic-Agents FINAL REPORT - {time.ctime()}", "", f"**Why it stopped:** {state.get('finishing')}", "",
         "Reference temperatures: " + ", ".join(f"{b} {t} K" for b, (k, t) in refs.items() if k == "ref"), ""]
    if m:
        L += [f"**Per-aromatic effect model:** {m['n_rows']} single edits over {m['n_backbones']} backbones; train R2 {m['train_r2']:.3f}; "
              f"leave-one-backbone-out RMSE {m['lobo_rmse']} vs {m['lobo_baseline_rmse']} for a no-context baseline (target units)", "",
              "Surviving terms (standardized; in the target's units - see target_mode in config.json):", ""]
        L += [f"- {k}: {v:+.4f}" for k, v in sorted(m["surviving"].items(), key=lambda t: -abs(t[1]))] or ["- none"]
    else: L += ["**Effect model:** not fitted"]
    pm = models.get("pair")
    if pm: L += ["", f"**Pair (non-additivity) model:** {pm['n_rows']} pairs; LOBO RMSE {pm['lobo_rmse']} vs baseline {pm['lobo_baseline_rmse']}", ""] + ([f"- {k}: {v:+.4f}" for k, v in sorted(pm["surviving"].items(), key=lambda t: -abs(t[1]))] or ["- none (pairs additive)"])
    if na: L += ["", "## Non-additivity (pairs)", "", "| pair | measured | sum of singles | non-additivity |", "|---|---|---|---|"] + [f"| {x['variant']} | {pct(x['delta_pair'])} | {pct(x['sum_singles'])} | {pct(x['nonadditivity'])} |" for x in na]
    if preds:
        d = {x["variant"]: x for x in preds}
        L += ["", "## TAU5* transfer test (never used in training)", "", "| variant | measured | additive | + pairs |", "|---|---|---|---|"] + [f"| {v} | {pct(x['actual'])} | {pct(x['predicted'])} | {pct(x.get('predicted_pairs'))} |" for v, x in d.items()]
        if all(v in d for v in ("R2aroS", "R2R3aroS")):
            for kind in ("actual", "predicted", "predicted_pairs"):
                L.append(f"- {kind}: R2R3aroS {pct(d['R2R3aroS'].get(kind))} vs R2aroS {pct(d['R2aroS'].get(kind))} (measured signature: double ~= R2 alone)")
        if all(v in d for v in ("R2aroS", "R3aroS")):
            for kind in ("actual", "predicted", "predicted_pairs"):
                r2, r3 = d["R2aroS"].get(kind, np.nan), d["R3aroS"].get(kind, np.nan)
                L.append(f"- {kind}: R2aroS {pct(r2)}, R3aroS {pct(r3)} -> R2 >> R3: {'YES' if np.isfinite(r2) and np.isfinite(r3) and r2 < r3 - 0.02 else 'no'}")
    open(p("final_report.md"), "w").write("\n".join(L) + "\n")
    open(p("STOP"), "w").write(f"auto-stop {time.ctime()}: {state.get('finishing')}\n"); state["finished"] = time.ctime()
    jid = sbatch("--job-name=AA_FINISHED --account=robustelli --mail-type=END --time=00:01:00 --mem=100M --output=logs/finished_%j.out --wrap='echo aromatic agents finished; cat final_report.md'")
    log(f"FINISHED ({state.get('finishing')}): final_report.md written, STOP created, email job {jid}")
