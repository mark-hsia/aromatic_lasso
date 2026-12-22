#!/usr/bin/env python3
"""Aromatic-Agents manager (v2): one autonomous step per wake, then re-queues itself (sbatch --begin).
Each backbone is studied at its own reference temperature (WT well condensed). If a backbone's reference T is
unknown, the manager first runs its WT at the next candidate T. Proposals go only to backbones with a known T_ref."""
import os, sys, json, time, fcntl, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aa_common import p, cfg, log, atomic_json, atomic_csv, sbatch, active_jobs
import harvest, chooser, finish
from build_variant import build
STATE = p("state.json")
def move_pending(c):
    """Pending agent GPU jobs on another partition (e.g. requeued after preemption) are moved to the configured partition/node."""
    import aa_common
    for l in aa_common.sh("squeue -h -u $USER -t PENDING -o '%i %j %P'").stdout.splitlines():
        f = l.split()
        if len(f) == 3 and (f[1].startswith("aa_slab") or f[1] == "aa_starling") and f[2] != c["gpu_partition"]:
            x = aa_common.sh(f"scontrol update jobid={f[0]} Partition={c['gpu_partition']} ReqNodeList={c.get('gpu_nodelist', 'turing01')}")
            log(f"moved pending job {f[0]} ({f[1]}) {f[2]} -> {c['gpu_partition']}" + ("" if x.returncode == 0 else f" FAILED: {x.stderr.strip()}"))
def fmt(x, f=".1f"):
    try: x = float(x); return format(x, f) if np.isfinite(x) else "-"
    except (TypeError, ValueError): return "-"
pct = finish.pct
def load_state():
    s = json.load(open(STATE)) if os.path.exists(STATE) else {}
    for k, v in dict(wake=0, batch=0, runs={}, history=[], starling_job=None).items(): s.setdefault(k, v)
    return s
def rk(V, T, rep=0): return f"{V}:{int(T)}:{int(rep)}"
def progress(V, T, rep=0):
    c = cfg(); sfx = "" if int(rep) == 0 else f"_r{int(rep):02d}"
    try: return json.load(open(p("run", f"slab_{c['salt_tag']}_z{c['z_mult']}", V, f"T{int(T)}{sfx}", "progress.json")))
    except Exception: return {}
def update_runs(state):
    jobs = active_jobs()
    for r in state["runs"].values():
        if r["status"] in ("harvested", "failed", "complete", "analysis_failed"): continue
        if progress(r["variant"], r["T"], r["rep"]).get("complete"): r["status"] = "complete"
        elif r.get("jobid") and str(r["jobid"]) in jobs: r["status"] = "running" if jobs[str(r["jobid"])][1] == "RUNNING" else "queued"
        else:
            r["status"] = "needs_resubmit"; s = progress(r["variant"], r["T"], r["rep"]).get("steps_done", 0)
            if s > r.get("last_steps", -1): r["retries"] = 0
            r["last_steps"] = s
def do_harvest(state, df, meta):
    n = 0
    for k, r in state["runs"].items():
        if r["status"] not in ("complete", "analysis_failed") or r.get("afail", 0) >= 3: continue
        s = harvest.analyze(r["variant"], r["T"], r["rep"])
        if s is None: r["status"] = "analysis_failed"; r["afail"] = r.get("afail", 0) + 1; continue
        row = harvest.label_row(r["variant"], r["T"], s, meta, r.get("campaign", "")); row["rep"] = int(r["rep"]); df = harvest.upsert(df, row); r["status"] = "harvested"; n += 1
        log(f"harvested {k}: rho_core {fmt(row['rho_dense_core'])} +/- {fmt(row['rho_dense_core_err'])} slab_ok {row['slab_ok']}")
    return df, n
def merge_rg(df, cand):
    f = p("data", "rg_cache.csv")
    if not os.path.exists(f): return df, cand
    rc = pd.read_csv(f).drop_duplicates("sequence").set_index("sequence")
    for x in (df, cand):
        for col in ("rg_mean_nm", "rg_width_nm"): x[col] = x.sequence.map(rc[col])
    return df, cand
def maybe_starling(state, df, cand, dry):
    f = p("data", "rg_cache.csv"); have = set(pd.read_csv(f).sequence) if os.path.exists(f) else set()
    need = (set(df.sequence.dropna()) | set(cand.sequence)) - have
    if not need or (state.get("starling_job") and str(state["starling_job"]) in active_jobs()): return
    if dry: log(f"dry-run: would submit STARLING for {len(need)} sequences"); return
    state["starling_job"] = sbatch("jobs/starling.slurm"); log(f"submitted STARLING for {len(need)} sequences: job {state['starling_job']}")
def submit_pack(tokens, label):
    c = cfg(); n = len(tokens); rl = ";".join(f"{V}:{int(T)}:{int(r)}" for V, T, r in tokens)
    return sbatch(f"--job-name=aa_slab_{label} --partition={c['gpu_partition']} --account=robustelli --nodelist={c.get('gpu_nodelist', 'turing01')} --gpus={n} --cpus-per-task={2*n} --mem={max(16, 12*n)}G "
                  f"--time={c['pack_time']} --export=ALL,HPST_RUNLIST='{rl}',HPST_SALT_TAG={c['salt_tag']},HPST_Z_MULT={c['z_mult']} jobs/slab_pack.slurm")
def requeue():
    c = cfg(); me = os.environ.get("SLURM_JOB_ID"); pend = [i for i, (j, t) in active_jobs().items() if j == "aa_manager" and i != me]
    if pend: log(f"manager already queued {pend}; not re-queuing"); return
    h = int(c["wake_hours"]); log(f"re-queued manager: job {sbatch('--begin=now+%dhours jobs/manager.slurm' % h)} (+{h} h)")
NAMES = {"FUS_LCD": "FUS-LCD", "A1_LCD": "hnRNPA1-LCD", "TDP43_CTD": "TDP-43 CTD", "DDX4_N1": "DDX4-N1", "tau5": "TAU5* (held out)"}
def _num(x):
    try: x = float(x); return x if np.isfinite(x) else None
    except (TypeError, ValueError): return None
def _pm(v, e=None, k=100.0, d=1):
    v, e = _num(v), _num(e)
    if v is None: return "–"
    return f"{k*v:+.{d}f}" + (f" ± {k*abs(e):.{d}f}" if e is not None else "")
def _pc(v, e=None): return (_pm(v, e) + "%") if _num(v) is not None else "–"
def _bb_of(name, c):
    for b in sorted(c["backbones"], key=len, reverse=True):
        if name.startswith(b): return b
    return "tau5"
def _purpose(name, camp, wts, c):
    b = _bb_of(name, c); seq = wts.get(b, ""); nm = NAMES.get(b, b)
    def res(i):
        try: i = int(i); return f"{seq[i]}{i+1}" if seq else f"#{i+1}"
        except (ValueError, IndexError): return "?"
    if "_eps" in name:
        try: sc = int(name.rsplit("_eps", 1)[1]) / 100
        except ValueError: sc = None
        if sc and sc > 1: return f"{nm} | sensitivity (contacts +{100*(sc-1):.0f}%)"
        if sc: return f"{nm} | margin (contacts −{100*(1-sc):.0f}%)"
    if "_A_s" in name: return f"{nm} | remove {res(name.rsplit('_A_s', 1)[1])}"
    if "_B_s" in name:
        i, j = name.rsplit("_B_s", 1)[1].split("_"); return f"{nm} | remove pair {res(i)}+{res(j)}"
    if "_X_" in name: return f"{nm} | swap {name.rsplit('_X_', 1)[1]}"
    if "_NR_s" in name: return f"{nm} | Ala context + remove {res(name.rsplit('_NR_s', 1)[1])}"
    if "_N_s" in name:
        t = name.rsplit("_N_s", 1)[1]
        return f"{nm} | Ala context near {res(t.split('_')[0])}" + (" (+2% sensitivity)" if "eps" in t else "")
    if "_R_a" in name: return f"{nm} | region {'A+B' if '_R_ab' in name else 'A'} knockout"
    if "_R_b" in name: return f"{nm} | region B knockout"
    return f"{nm} | " + {"wt_replicate": "WT repeat", "ref_T_scan": "WT at new T", "slope_scan": "T reference (retired)", "cold_start": "initial run"}.get(camp, camp or "run")
def _model_block(m, S, feats_all, hist, label, plain):
    L = []
    if not m:
        return [f"**{label}:** not fitted (rows {len(S)}/{len(feats_all) + 2})"]
    f = m["feats"]; mu = np.array(m["scaler_mean"]); sd = np.array(m["scaler_scale"]); beta = np.array([m["coef"][k] for k in f])
    braw = beta / sd; b0 = m["intercept"] - float(np.sum(beta * mu / sd))
    X = S[f].astype(float).to_numpy() if len(S) else np.zeros((0, len(f)))
    pred = m["intercept"] + ((X - mu) / sd) @ beta if len(X) else np.array([])
    tr = float(np.sqrt(np.mean((pred - S.y.to_numpy(float)) ** 2))) if len(X) else None
    lo, bl = m.get("lobo_rmse"), m.get("lobo_baseline_rmse")
    L += [f"**{label}:** n = {m['n_rows']} from {m['n_backbones']} protein(s) · LASSO α = {m['alpha']:.4g} · R² = {m['train_r2']:.2f} · "
          f"RMSE fit {'–' if tr is None else f'{100*tr:.2f}'} · RMSE held-out protein {'–' if lo is None else f'{100*lo:.2f}'} · RMSE average-only {'–' if bl is None else f'{100*bl:.2f}'} (% contacts)", "",
          "```", "y = b0 + " + " + ".join(f"b{i+1}·{k}" for i, k in enumerate(f)) + "      (y in % contacts)", "```", "",
          "| parameter | feature | b (real units) | β (standardized) | β history (old → new) | feature mean | feature sd |", "|---|---|---|---|---|---|---|",
          f"| b0 | intercept | {100*b0:+.3f} | {100*m['intercept']:+.3f} | | | |"]
    for i, k in enumerate(f):
        h = [x["coef"].get(k) for x in hist[-5:] if k in x.get("coef", {})]
        hs = " → ".join(f"{100*v:+.2f}" for v in h) if h else ""
        L.append(f"| b{i+1} | {k} ({plain.get(k, k)}) | {100*braw[i]:+.3f} | {100*beta[i]:+.3f} | {hs} | {mu[i]:.3f} | {sd[i]:.3f} |")
    return L
def write_report(state, df, refs, eff, model, notes, prop, preds, na, sl=None, pair_model=None, se=None, sw=None, mg=None, preview=None):
    c = cfg(); se = se or {}; mg = mg or {}; sw = sw or []; preview = preview or []; dfc = chooser.collapse(df); mode = c.get("target_mode", "stickiness")
    PLAIN = {"end_dist": "distance from nearer end / length", "is_W": "1 if Trp", "is_Y": "1 if Tyr", "loc_aro": "aromatic fraction within ±7",
             "loc_ncpr": "net charge per residue within ±7", "d_omega_aro": "change in Ω_aro", "lam_self": "HPS-T λ of the removed residue", "loc_lam": "mean λ within ±7", "d_near_aro": "residues to nearest aromatic (cap 30)",
             "n_R": "Arg within ±7", "n_K": "Lys within ±7", "n_DE": "Asp+Glu within ±7", "frac_removed": "fraction of the protein's aromatics removed",
             "inv_sep": "1 / residues apart",
             "aro_between": "aromatic fraction between the two", "n_W": "number of Trp", "mean_loc_ncpr": "mean local net charge"}
    wts = {}
    for b, (k, T) in refs.items():
        w = dfc[(dfc.variant == chooser.wt_variant(b)) & (dfc.temperature.astype(float) == float(T or -1))]
        if len(w): wts[b] = w.iloc[0]
    seqs = {b: w.sequence for b, w in wts.items()}
    runs = state["runs"]; act = [(k, r) for k, r in runs.items() if r["status"] in ("running", "queued", "needs_resubmit", "complete")]
    nrun = sum(r["status"] == "running" for _, r in act); fin = c.get("finish", {}); hist = state.get("model_history", [])
    L = [f"# Aromatic-Agents — {time.strftime('%a %d %b %Y, %H:%M')}", "",
         f"simulations {sum(r.get('campaign') != 'cold_start' for r in runs.values())}/{fin.get('max_runs', '?')} · running {nrun} · waiting {len(act) - nrun} · "
         f"finished {sum(r['status'] == 'harvested' for r in runs.values())} · model updates {len(hist)} (stop after {fin.get('stable_rounds', 3)} stable) · next update ~{c['wake_hours']} h · stop: `touch STOP`"
         + (f" · **finishing: {state['finishing']}**" if state.get("finishing") else "")
         + (f" · run limit {c.get('max_active_runs')} while the oligomer job is queued (back to {c['restore_max_active_runs']} automatically)" if c.get("restore_max_active_runs") else ""), "",
         "## Proteins (WT)", "",
         "| protein | T_ref (K) | ρ_dense (mg/mL) | c_sat/ρ | sensitivity (mg/mL per 1% contacts) | margin (% weakening) | removals | mean effect (% contacts) |", "|---|---|---|---|---|---|---|---|"]
    for b, (k, T) in refs.items():
        w = wts.get(b); e = se.get(b, {}); g = mg.get(b, {})
        sens = (f"{e['slope']/100:.1f} ({e.get('n_points', 0)} pts)" if e.get("status") == "ok"
                else ("not monotonic" if e.get("status") == "flat" else "pending"))
        if g.get("status") == "ok": marg = f"{100*g['margin']:.1f} ± {100*g['err']:.1f}"
        elif g.get("status") == "beyond": marg = f"> {100*float(c.get('margin_max_weakening', 0.5)):.0f}"
        else:
            t = [f"−{100*x:.0f}%" for x, _, dd in g.get("points", []) if not dd]
            marg = "pending" + (f" (droplet at {', '.join(t)})" if t else "")
        x = eff[(eff.backbone_id == b) & (eff.n_edits == 1)].delta_E.astype(float).dropna() if len(eff) else pd.Series(dtype=float)
        n_all = int(((eff.backbone_id == b) & (eff.n_edits == 1)).sum()) if len(eff) else 0
        cs = _num(w.csat_vapor) if w is not None else None; rho = _num(w.rho_dense_core) if w is not None else None
        L.append(f"| {NAMES.get(b, b)} | {T if k == 'ref' else 'searching'} | {f'{rho:.0f}' if rho else '–'} | {f'{(cs or 0)/rho:.3f}' if rho else '–'} | {sens} | {marg} | {n_all} | {_pm(x.mean()) if len(x) else '–'} |")
    ab = set("FWY")
    def nbrs(seq, i): return sum(a in ab for j, a in enumerate(seq[max(0, i-7):i+8]) if max(0, i-7) + j != i)
    L += ["", "## Single removals (→ Ser)", "", "| protein | residue | position | aromatics ±7 | Δρ_dense | effect (% contacts) | share of margin |", "|---|---|---|---|---|---|---|"]
    S1 = eff[eff.n_edits == 1] if len(eff) else eff
    for b in [b for b in refs if b != "tau5"]:
        rows = S1[S1.backbone_id == b] if len(S1) else S1
        if not len(rows): continue
        g = mg.get(b, {}); M = g.get("margin") if g.get("status") == "ok" else None; first = True
        for _, r in sorted(rows.iterrows(), key=lambda t: t[1].edits[0][0]):
            i, res, _, _ = r.edits[0]; n_ = len(r.wt_seq)
            shr = (_pm(_num(r.delta_E) / M, None, 100, 0) + "%") if (M and _num(r.delta_E) is not None) else "–"
            L.append(f"| {NAMES.get(b, b) if first else ''} | {res}{i+1}{'' if str(r.status) == 'done' else ' (no droplet)'} | {100*i/n_:.0f}% | {nbrs(r.wt_seq, i)} | {_pc(r.delta, r.delta_err)} | {_pm(r.delta_E, r.delta_E_err)} | {shr} |"); first = False
    L += ["", "## Pairs", ""]
    if na:
        L += ["| protein | pair | apart | Δρ pair | Δρ sum of singles | difference | difference (% contacts) |", "|---|---|---|---|---|---|---|"]
        L += [f"| {NAMES.get(x['backbone_id'], x['backbone_id'])} | {(x['subs'] if isinstance(x['subs'], str) else '').replace('/', ' + ')} | {x['sep']} | {_pc(x['delta_pair'], x.get('err'))} | {_pc(x['sum_singles'])} | {_pc(x['nonadditivity'])} | {_pm(x.get('nonadditivity_K'))} |" for x in na]
    else: L.append("none")
    if sw:
        sing = {(r.backbone_id, r.edits[0][0]): r for _, r in S1.iterrows()} if len(S1) else {}
        L += ["", "## Swaps", "", "| protein | swap | Δρ_dense | effect (% contacts) | removal at same site (% contacts) |", "|---|---|---|---|---|"]
        for x in sw:
            rr = sing.get((x["backbone_id"], x["pos"]))
            L.append(f"| {NAMES.get(x['backbone_id'], x['backbone_id'])} | {x['subs']} | {_pc(x['delta'])} | {_pm(x['delta_E'])} | {_pm(rr.delta_E) if rr is not None else '–'} |")
    ce = chooser.context_effects(df, refs, c, eff) if c.get("spacer_campaign") else []
    if ce:
        L += ["", "## Spacer context (G/S/N/Q within ±3 → Ala)", "", "| protein | site | mean λ within ±7 | effect in Ala context (% contacts) | effect in WT context | ratio |", "|---|---|---|---|---|---|"]
        for x in ce:
            a_, b_ = _num(x["in_context"]), _num(x["in_wt"])
            L.append(f"| {NAMES.get(x['backbone_id'], x['backbone_id'])} | {x['site']+1} | {x['loc_lam']:.2f} | {_pm(x['in_context'])}{'' if x['have_eps'] else ' (own sensitivity pending)'} | {_pm(x['in_wt'])} | {f'{a_/b_:.2f}x' if (a_ and b_) else '–'} |")
    rg_ = chooser.region_effects(df, refs, c, eff, se) if c.get("region_campaign") else []
    if rg_:
        L += ["", "## Region knockouts", "", "| protein | group | aromatics | measured (% contacts) | sum of parts | difference |", "|---|---|---|---|---|---|"]
        for x in rg_:
            L.append(f"| {NAMES.get(x['backbone_id'], x['backbone_id'])} | {x['group']} | {x['n_aro']} | {'dissolved' if x['dissolved'] else _pm(x['measured'])} | {_pm(x['sum_singles'])} | {_pm(x['nonadd'])} |")
    S = chooser.single_rows(eff, mode) if len(eff) else pd.DataFrame(); P = chooser.pair_rows(eff, mode) if len(eff) else pd.DataFrame()
    L += ["", "## Model", ""] + _model_block(model, S, chooser.FEATS, hist, "Single-removal model", PLAIN)
    wait = [NAMES.get(b, b) for b, v in se.items() if v.get("status") != "ok" and b != "tau5"]
    if wait: L.append(f"\nexcluded until sensitivity is measured: {', '.join(wait)}")
    L += [""] + _model_block(pair_model, P, chooser.PAIR_F, [], "Pair model (y = pair minus sum of singles)", PLAIN)
    L += ["", "## TAU5* (held out)", ""]
    if preds:
        d = {x["variant"]: x for x in preds}; hp = bool(pair_model)
        L += ["| variant | removed | Δρ measured | Δρ predicted (sum)" + (" | Δρ predicted (+ pairs)" if hp else "") + " |", "|---|---|---|---" + ("|---" if hp else "") + "|"]
        L += [f"| {v} | {x['n_edits']} | {_pc(x['actual'])} | {_pc(x['predicted'])}" + (f" | {_pc(x.get('predicted_pairs'))}" if hp else "") + " |" for v, x in d.items()]
        err = [x["predicted"] - x["actual"] for x in preds if _num(x["predicted"]) is not None and _num(x["actual"]) is not None]
        if err: L.append(f"\nRMSE (Δρ) = {100*float(np.sqrt(np.mean(np.square(err)))):.1f}%" + (f" · R2aroS vs R3aroS: measured {_pc(d['R2aroS']['actual'])} / {_pc(d['R3aroS']['actual'])}, predicted {_pc(d['R2aroS']['predicted'])} / {_pc(d['R3aroS']['predicted'])}" if "R2aroS" in d and "R3aroS" in d else ""))
    else: L.append("no prediction (" + ("model not fitted" if not model else "TAU5* sensitivity pending") + ")")
    import glob as _g
    og = sorted(_g.glob(p("results", "oligo", "*", "progress.json")))
    if og:
        L += ["", "## Oligomer test (WT, cubic box)", "", "| run | done (ns) | of | updated |", "|---|---|---|---|"]
        for f_ in og:
            try: g_ = json.load(open(f_)); L.append(f"| {os.path.basename(os.path.dirname(f_))} | {g_['ns']:.0f} | {g_.get('total_ns', '?')} | {g_.get('updated', '')} |")
            except Exception: pass
        sm = p("results", "oligo", "summary.md")
        if os.path.exists(sm): L.append(f"\nverdict: see results/oligo/summary.md")
    L += ["", "## Running / waiting", ""]
    if act:
        L += ["| protein | run | T (K) | state |", "|---|---|---|---|"]
        L += [f"| {_purpose(r['variant'], r.get('campaign', ''), seqs, c)} | {r['T']} | {r['status'].replace('needs_resubmit', 'restarting').replace('complete', 'analysing')} |" for _, r in sorted(act, key=lambda t: t[1].get("campaign", ""))]
    else: L.append("none")
    failed = [k for k, r in runs.items() if r["status"] == "failed"]
    if failed: L.append(f"\nfailed: {', '.join(failed)}")
    L += ["", f"## Planned (in order, as slots free; batch size {c['max_batch']}, {c.get('max_active_runs', 7)} slots)", ""]
    if preview:
        L += ["| # | protein | run | T (K) | campaign |", "|---|---|---|---|---|"]
        L += [f"| {i+1} | {_purpose(n, camp, seqs, c)} | {T} | {camp} |" for i, (n, T, camp) in enumerate(preview)]
    else: L.append("nothing planned")
    open(p("report.md.tmp"), "w").write("\n".join(L) + "\n"); os.replace(p("report.md.tmp"), p("report.md"))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-requeue", action="store_true")
    a = ap.parse_args(); c = cfg(); os.makedirs(p("logs"), exist_ok=True)
    hold = c.get("restore_max_active_runs")
    if hold:                                               # oligomer test running: keep the reduced run limit until its job leaves the queue
        try: oj = [i for i, (j, t) in active_jobs().items() if j == "aa_oligo"]
        except Exception as e: oj = None; log(f"oligomer job check failed: {e}")
        if oj == [] and not a.dry_run:
            c2 = json.load(open(p("config.json"))); c2["max_active_runs"] = int(hold); c2.pop("restore_max_active_runs", None)
            atomic_json(p("config.json"), c2); c = cfg(); log(f"oligomer job no longer queued: run limit restored to {hold}")
    lock = open(p(".manager.lock"), "w")
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: log("another manager holds the lock; exiting"); return
    state = load_state(); state["wake"] += 1; log(f"=== wake {state['wake']} ({'DRY RUN' if a.dry_run else 'live'}) v2 ===")
    if os.path.exists(p("STOP")):
        log("STOP present: no action, no re-queue"); state["history"].append([time.ctime(), "stopped"]); atomic_json(STATE, state); return
    move_pending(c)
    meta = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json"))); df = pd.read_csv(p("log.csv")); cand = pd.read_csv(p("candidates.csv"))
    update_runs(state); df, nh = do_harvest(state, df, meta); df = harvest.refresh_test_rows(df, meta); df, cand = merge_rg(df, cand)
    atomic_csv(df, p("log.csv")); atomic_csv(cand, p("candidates.csv")); atomic_json(STATE, state)
    maybe_starling(state, df, cand, a.dry_run)
    refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"]); notes = []
    mode = c.get("target_mode", "stickiness"); sl = {}; se = chooser.eps_slopes(df, refs, c); mg = chooser.margins(df, refs, c)
    eff = chooser.effect_table(df, refs, "train", sl, se); model = chooser.fit(chooser.single_rows(eff, mode), notes) if len(eff) else None
    srcs = {"kelvin": (sl, "temperature"), "stickiness": (se, "stickiness")}
    if mode in srcs:
        waiting = [b for b, v in srcs[mode][0].items() if v["status"] != "ok" and b != "tau5"]
        if waiting: notes.append(f"target ({mode}) needs each WT's {srcs[mode][1]} sensitivity; still waiting for: {', '.join(waiting)} (their edits are excluded until then)")
    if not len(eff): notes.append("effect model: no edits measured at a reference T yet")
    eff_te = chooser.effect_table(df, {"tau5": refs.get("tau5", ("none", None))}, "test", sl, se)
    P = chooser.pair_rows(eff, mode); pair_model = chooser.fit(P, notes, chooser.PAIR_F, "pair") if len(P) else None
    if not len(P): notes.append("pair model: no pairs with both singles measured at reference T yet")
    state["pair_model_ok"] = pair_model is not None
    preds = chooser.predict_variants(model, eff_te, mode, pair_model, c.get("pair_max_sep", 40)) if model and len(eff_te) else None
    tcol = {"kelvin": "delta_K", "stickiness": "delta_E"}.get(mode, "delta"); na = chooser.nonadditivity(eff, tcol) if len(eff) else []
    sw = chooser.swap_table(df, refs, sl, se)
    finish.record(state, {"effect": model})
    atomic_json(p("model.json"), dict(wake=time.ctime(), refs=refs, eps_slopes=se, margins=mg, swaps=sw, target_mode=mode, model=model, pair_model=pair_model, notes=notes, test_predictions=preds, nonadditivity=na))
    for r in state["runs"].values():
        if r["status"] == "needs_resubmit" and r["retries"] >= c["max_retries"]: r["status"] = "failed"; log(f"FAILED after {r['retries']} retries: {r['variant']} T{r['T']}")
    active = sum(r["status"] in ("running", "queued") for r in state["runs"].values()); free = max(0, c["max_active_runs"] - active)
    resub = [r for r in state["runs"].values() if r["status"] == "needs_resubmit"][:free]; free -= len(resub)
    tokens = [(r["variant"], r["T"], r["rep"], r.get("campaign", "")) for r in resub]
    reason = state.get("finishing") or finish.check(state)
    if reason and not state.get("finishing"): state["finishing"] = reason; log(f"FINISHING: {reason} -> no new proposals; waiting for active runs")
    if reason: free = 0
    for bb, (kind, T) in refs.items():
        if kind != "need" or bb == "tau5" or free <= 0 or rk(bb, T) in state["runs"]: continue
        if f"{float(T)}" not in meta["variants"].get(bb, {}).get("systems", {}): log(f"no system for {bb} at {T} K; cannot scan"); continue
        tokens.append((bb, T, 0, "ref_T_scan")); free -= 1; log(f"reference-T scan: WT {bb} at {T} K")
    sc = float(c.get("eps_scale", 1.02))
    for bb, v in se.items():
        if v["status"] != "need" or free <= 0: continue
        V, T = v["variant"], v["T"]
        if rk(V, T) in state["runs"]: continue
        if not a.dry_run:
            try:
                import build_eps; build_eps.build_eps(V, "WT" if bb == "tau5" else bb, T, sc)
                meta = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json")))
            except Exception as e: log(f"BUILD FAILED {V}: {e}"); continue
        tokens.append((V, T, 0, "eps_scan")); free -= 1; log(f"stickiness-sensitivity run: {bb} WT at {T} K with contacts x{sc}")
    for bb, v in mg.items():
        for sc_m in v["next"]:
            if free <= 0: break
            V = chooser.eps_name(bb, c, sc_m); T = refs[bb][1]
            if rk(V, T) in state["runs"]: continue
            if not a.dry_run:
                try:
                    import build_eps; build_eps.build_eps(V, "WT" if bb == "tau5" else bb, T, sc_m)
                    meta = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json")))
                except Exception as e: log(f"BUILD FAILED {V}: {e}"); continue
            tokens.append((V, T, 0, "margin_scan")); free -= 1; log(f"stickiness-margin run: {bb} WT at {T} K with contacts x{sc_m}")
    for bb, sub in c.get("swaps", []):
        kind, T = refs.get(bb, ("none", None)); V = f"{bb}_X_{sub}"
        if kind != "ref" or free <= 0 or rk(V, T) in state["runs"]: continue
        if not a.dry_run:
            try: build(V, bb, [sub], temps=[int(T)]); meta = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json")))
            except Exception as e: log(f"BUILD FAILED {V}: {e}"); continue
        tokens.append((V, T, 0, "swap")); free -= 1; log(f"aromatic swap: {bb} {sub} at {T} K")
    for v in (chooser.spacer_variants(eff, c) if c.get("spacer_campaign") else []):
        bb = v["backbone_id"]; T = refs.get(bb, ("none", None))[1]
        if refs.get(bb, ("none",))[0] != "ref" or free <= 0: continue
        jobs = [(v["name"], v["subs"], "C_spacer")] + ([(v["name"] + "_eps102", None, "C_spacer_eps")] if v["kind"] == "context" else [])
        for nm, subs, camp in jobs:
            if free <= 0 or rk(nm, T) in state["runs"]: continue
            if not a.dry_run:
                try:
                    if subs is None:
                        import build_eps; build_eps.build_eps(nm, v["name"], T, float(c.get("eps_scale", 1.02)))
                    else: build(nm, bb, subs, temps=[int(T)])
                    meta = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json")))
                except Exception as e: log(f"BUILD FAILED {nm}: {e}"); continue
            tokens.append((nm, T, 0, camp)); free -= 1; log(f"spacer context: {nm} ({'+eps' if subs is None else '/'.join(subs)}) at {T} K")
    for v in (chooser.region_variants(eff, mg, c) if c.get("region_campaign") else []):
        bb = v["backbone_id"]; T = refs.get(bb, ("none", None))[1]
        if refs.get(bb, ("none",))[0] != "ref" or free <= 0 or rk(v["name"], T) in state["runs"]: continue
        if not a.dry_run:
            try: build(v["name"], bb, v["subs"], temps=[int(T)]); meta = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json")))
            except Exception as e: log(f"BUILD FAILED {v['name']}: {e}"); continue
        tokens.append((v["name"], T, 0, "D_region")); free -= 1
        log(f"region knockout {v['group']}: {bb} {len(v['subs'])} aromatics (margin {100*v['margin']:.1f}%) at {T} K")
    for nm in (c.get("repeat_variants") or (chooser.repeat_targets(eff, c, int(c.get("repeat_targets", 0))) if c.get("repeat_targets") else [])):
        hit = [r for r in state["runs"].values() if r["variant"] == nm]
        if not hit or free <= 0 or not all(r["status"] == "harvested" for r in hit): continue
        T = hit[0]["T"]; r_ = max(int(x["rep"]) for x in hit) + 1
        if r_ > int(c.get("repeat_count", 1)) or rk(nm, T, r_) in state["runs"]: continue
        tokens.append((nm, T, r_, "E_repeat")); free -= 1; log(f"repeat run: {nm} at {T} K, replicate {r_}")
    for bb, (kind, T) in refs.items():
        if kind != "ref" or bb == "tau5": continue
        for rep in range(1, int(c.get("wt_replicates", 1))):
            if free <= 0 or rk(bb, T, rep) in state["runs"]: continue
            tokens.append((bb, T, rep, "wt_replicate")); free -= 1; log(f"WT replicate: {bb} at {T} K, replicate {rep}")
    taken = {(s, float(t)) for s, t in zip(df.sequence, df.temperature)}
    for r in state["runs"].values():
        v = meta["variants"].get(r["variant"])
        if v: taken.add((v["sequence"], float(r["T"])))
    k = min(free, c["max_batch"]); ex = set(c.get("exclude_backbones", []))
    n1 = {b: int(((eff.backbone_id == b) & (eff.n_edits == 1)).sum()) if len(eff) else 0 for b in c["backbones"] if b not in ex}
    short = {b: n for b, n in n1.items() if n < int(c.get("singles_target", 0))}
    kp = 0 if short else int(round(k * c.get("pair_fraction", 0.34)))
    if short: notes.append("single removals first: " + ", ".join(f"{b} {n}/{c.get('singles_target')}" for b, n in sorted(short.items())) + "; pairs resume after that")
    pp = chooser.propose(cand[cand.campaign == "B_pair"], df, refs, taken, kp, c["per_backbone_cap"], ex, cand) if kp > 0 else cand.head(0)
    ps = chooser.propose(cand[cand.campaign == "A_single"], df, refs, taken, k - len(pp), c["per_backbone_cap"], ex, cand)
    prop = pd.concat([x for x in (ps, pp) if len(x)], ignore_index=True) if (len(ps) or len(pp)) else cand.head(0)
    atomic_csv(prop, p("proposals.csv"))
    if not reason and free > 0 and len(prop) == 0 and not tokens and not any(k == "need" for b, (k, t) in refs.items() if b != "tau5"):
        state["finishing"] = reason = "candidate pool exhausted"; log("FINISHING: candidate pool exhausted")
    if not a.dry_run:
        for _, r in prop.iterrows():
            try: build(r["name"], r["backbone_id"], r["subs"].split("/"), temps=[int(r["T"])]); tokens.append((r["name"], int(r["T"]), 0, r["campaign"]))
            except Exception as e: log(f"BUILD FAILED {r['name']}: {e}")
        if tokens:
            jid = submit_pack([t[:3] for t in tokens], f"w{state['wake']}")
            if jid:
                state["batch"] += 1
                for V, T, rep, camp in tokens:
                    k = rk(V, T, rep)
                    if k in state["runs"]: state["runs"][k]["retries"] += 1
                    else: state["runs"][k] = dict(variant=V, T=int(T), rep=int(rep), retries=0, campaign=camp)
                    state["runs"][k].update(jobid=str(jid), status="queued")
                log(f"submitted {len(tokens)} runs as job {jid}: {[f'{t[0]}@{t[1]}' for t in tokens]}")
    elif tokens or len(prop): log(f"dry-run: would submit {[f'{t[0]}@{t[1]}' for t in tokens]} + build/submit {[f'{n}@{t}' for n, t in zip(prop.get('name', []), prop.get('T', []))]}")
    state["history"].append([time.ctime(), f"wake {state['wake']}: harvested {nh}, active {active}, submitted {0 if a.dry_run else len(tokens)}"])
    atomic_json(STATE, state)
    preview = []
    try:
        meta2 = json.load(open(p("inputs", f"build_meta_{c['salt_tag']}.json"))); inq = set(state["runs"])
        preview += [(r["variant"], r["T"], r.get("campaign", "")) for r in state["runs"].values() if r["status"] == "needs_resubmit"]
        preview += [(v["variant"], v["T"], "eps_scan") for b, v in se.items() if v["status"] == "need" and rk(v["variant"], v["T"]) not in inq]
        for b, v in mg.items():
            preview += [(chooser.eps_name(b, c, s), refs[b][1], "margin_scan") for s in v["next"] if rk(chooser.eps_name(b, c, s), refs[b][1]) not in inq]
        preview += [(f"{b}_X_{s}", refs[b][1], "swap") for b, s in c.get("swaps", []) if refs.get(b, ("none",))[0] == "ref" and rk(f"{b}_X_{s}", refs[b][1]) not in inq]
        preview += [(b, T, "wt_replicate") for b, (k, T) in refs.items() if k == "ref" and b != "tau5" for r_ in range(1, int(c.get("wt_replicates", 1))) if rk(b, T, r_) not in inq]
        tk = {(s, float(t)) for s, t in zip(df.sequence, df.temperature)}
        for r in state["runs"].values():
            v = meta2["variants"].get(r["variant"])
            if v: tk.add((v["sequence"], float(r["T"])))
        kk = int(c["max_batch"]); ex2 = set(c.get("exclude_backbones", []))
        kp2 = 0 if short else int(round(kk * c.get("pair_fraction", 0.34)))
        preview += [(v["name"], refs[v["backbone_id"]][1], "C_spacer") for v in (chooser.spacer_variants(eff, c) if c.get("spacer_campaign") else [])
                    if refs.get(v["backbone_id"], ("none",))[0] == "ref" and rk(v["name"], refs[v["backbone_id"]][1]) not in inq]
        preview += [(v["name"], refs[v["backbone_id"]][1], "D_region") for v in (chooser.region_variants(eff, mg, c) if c.get("region_campaign") else [])
                    if refs.get(v["backbone_id"], ("none",))[0] == "ref" and rk(v["name"], refs[v["backbone_id"]][1]) not in inq]
        pp2 = chooser.propose(cand[cand.campaign == "B_pair"], df, refs, tk, kp2, c["per_backbone_cap"], ex2, cand) if kp2 > 0 and not state.get("finishing") else cand.head(0)
        ps2 = chooser.propose(cand[cand.campaign == "A_single"], df, refs, tk, kk - len(pp2), c["per_backbone_cap"], ex2, cand) if not state.get("finishing") else cand.head(0)
        preview += [(r["name"], int(r["T"]), r["campaign"]) for x in (ps2, pp2) if len(x) for _, r in x.iterrows()]
    except Exception as e: log(f"planning preview failed: {e}")
    write_report(state, df, refs, eff, model, notes, prop, preds, na, sl, pair_model, se, sw, mg, preview)
    if state.get("finishing") and finish.settled(state) and not a.dry_run:
        finish.finalize(state, {"effect": model, "pair": pair_model}, preds, refs, na); atomic_json(STATE, state); return
    if not (a.no_requeue or a.dry_run): requeue()
if __name__ == "__main__": main()
