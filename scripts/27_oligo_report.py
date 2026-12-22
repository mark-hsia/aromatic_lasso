"""Oligomer test verdict. Stage 1 (detectable): per protein and concentration, fraction of chains in clusters (>= 2 chains), weight-average cluster size,
largest cluster, droplet flag, and reproducibility of the per-residue contact profile (first vs second half). Stage 2 (predictive): within each protein,
do aromatics with more inter-chain contacts in oligomers have larger measured removal effects in the condensate? Plus TAU5* R2 vs R3 contacts."""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); import chooser
NM = {"FUS_LCD": "FUS", "A1_LCD": "A1", "TDP43_CTD": "TDP43", "DDX4_N1": "DDX4", "tau5": "TAU5*"}
def load(d):
    pr = json.load(open(os.path.join(d, "progress.json"))); f = glob.glob(os.path.join(d, "accum_*.npz"))
    return pr, ({k: v for k, v in np.load(f[0]).items()} if f else None)
def stage1(pr, A):
    n = pr["n_chains"]; eq = A["t_ns"] > pr["equil_ns"]; fr = A["frac"][eq]; lg = A["largest"][eq]; nb = len(A["bcnt"])
    blocks = np.array_split(fr, max(nb, 1)) if len(fr) else []; bm = np.array([b.mean() for b in blocks if len(b)])
    se = float(bm.std(ddof=1) / np.sqrt(len(bm))) if len(bm) > 1 else np.nan
    h = A["bhist"].mean(0) if nb else np.zeros(n + 1); s = np.arange(n + 1); mw = float((s ** 2 * h).sum() / max((s * h).sum(), 1e-12))
    r = np.nan
    if nb >= 4:
        a_, b_ = A["bcnt"][: nb // 2].mean(0), A["bcnt"][nb // 2:].mean(0); k = (a_ + b_) > 0
        if k.sum() > 3: r = float(np.corrcoef(a_[k], b_[k])[0, 1])
    return dict(ns=pr["ns"], frames=int(eq.sum()), blocks=nb, frac=float(fr.mean()) if len(fr) else np.nan, frac_se=se, mw=mw,
                largest=float(lg.mean()) if len(lg) else np.nan, droplet=bool(len(lg) and lg.mean() > 0.5 * n), r_half=r)
def main():
    c = json.load(open("config.json")); df = pd.read_csv("log.csv"); refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"])
    se = chooser.eps_slopes(df, refs, c); eff = chooser.effect_table(df, refs, "train", {}, se); S1 = eff[eff.n_edits == 1] if len(eff) else eff
    rows, prof = [], {}
    for d in sorted(glob.glob(os.path.join("results", "oligo", "*_T*_c*uM"))):
        if not os.path.exists(os.path.join(d, "progress.json")): continue
        pr, A = load(d); bb = pr["spec"].split(":")[0]
        if A is None: continue
        s = stage1(pr, A); s.update(protein=bb, conc=pr["conc_uM"], complete=pr["complete"]); rows.append(s)
        if len(A["bcnt"]): prof[(bb, pr["conc_uM"])] = (A["bcnt"].mean(0), s)
    rows.sort(key=lambda s: (s["protein"], s["conc"]))
    L = ["# Oligomer test", "", "## Stage 1: does HPS-T resolve oligomers?", "",
         "| protein | µM | ns | blocks | chains in clusters | weight-avg size | largest | droplet | split-half r |", "|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        L.append(f"| {NM.get(s['protein'], s['protein'])} | {s['conc']:g} | {s['ns']:.0f}{'' if s['complete'] else ' (running)'} | {s['blocks']} | "
                 f"{s['frac']:.3f} ± {s['frac_se']:.3f} | {s['mw']:.2f} | {s['largest']:.1f} | {'yes' if s['droplet'] else 'no'} | {s['r_half']:.2f} |")
    det = {}
    for s in rows:
        ok = (not s["droplet"]) and np.isfinite(s["frac"]) and s["frac"] > 0.05 and np.isfinite(s["frac_se"]) and s["frac"] > 3 * s["frac_se"] and np.isfinite(s["r_half"]) and s["r_half"] >= 0.8
        if ok and (s["protein"] not in det or s["conc"] > det[s["protein"]]): det[s["protein"]] = s["conc"]
    L += ["", "criterion: no droplet, > 5% of chains in clusters, > 3 SE, split-half r >= 0.8", "",
          "| protein | stage 1 |", "|---|---|"] + [f"| {NM.get(b, b)} | {'PASS at ' + format(det[b], 'g') + ' µM' if b in det else 'not yet'} |" for b in sorted({s['protein'] for s in rows})]
    L += ["", "## Stage 2: do oligomer contacts predict condensate removal effects?", ""]
    xs, ys, grp = [], [], []; det_rows = []
    for b, C in det.items():
        if b == "tau5": continue
        cnt = prof[(b, C)][0]; sub = S1[S1.backbone_id == b] if len(S1) else S1
        for _, r in sub.iterrows():
            if not np.isfinite(chooser._f(r.delta_E)): continue
            i = r.edits[0][0]; xs.append(cnt[i]); ys.append(r.delta_E * 100); grp.append(b); det_rows.append((b, f"{r.edits[0][1]}{i + 1}", cnt[i], r.delta_E * 100))
    if len(xs) >= 6 and len(set(grp)) >= 1:
        X = pd.DataFrame(dict(x=xs, y=ys, g=grp)); z = X.groupby("g")[["x", "y"]].transform(lambda v: (v - v.mean()) / (v.std(ddof=0) + 1e-12))
        r_obs = float(np.corrcoef(z.x, z.y)[0, 1]); rng = np.random.default_rng(0); null = []
        for _ in range(10000):
            zz = z.y.copy()
            for g in X.g.unique(): idx = X.index[X.g == g]; zz.loc[idx] = rng.permutation(zz.loc[idx].to_numpy())
            null.append(np.corrcoef(z.x, zz)[0, 1])
        pval = float(np.mean(np.array(null) <= r_obs))
        L += [f"within-protein correlation of aromatic contact number vs removal effect: r = {r_obs:+.2f} (n = {len(xs)}, {len(set(grp))} proteins), "
              f"one-sided permutation p = {pval:.4f} (expected sign: negative)", f"stage 2: {'PASS' if (r_obs < 0 and pval < 0.05) else 'not shown'}", "",
              "| protein | residue | contacts per frame (oligomer) | removal effect (% contacts) |", "|---|---|---|---|"]
        L += [f"| {NM.get(b, b)} | {res} | {x:.3f} | {y:+.2f} |" for b, res, x, y in det_rows]
    else: L.append(f"needs stage-1 PASS in training proteins and >= 6 measured removals (have {len(xs)})")
    if "tau5" in det:
        te = chooser.effect_table(df, {"tau5": refs["tau5"]}, "test", {}, se); cnt = prof[("tau5", det["tau5"])][0]; g = {}
        for _, r in te.iterrows():
            if r.variant in ("R2aroS", "R3aroS"): g[r.variant] = [cnt[e[0]] for e in r.edits if e[2] == 1]
        if g: L += ["", "TAU5* aromatic contacts in oligomers: " + "; ".join(f"{k} mean {np.mean(v):.3f} ({', '.join(f'{x:.3f}' for x in v)})" for k, v in g.items())]
    os.makedirs(os.path.join("results", "oligo"), exist_ok=True); open(os.path.join("results", "oligo", "summary.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
if __name__ == "__main__": main()
