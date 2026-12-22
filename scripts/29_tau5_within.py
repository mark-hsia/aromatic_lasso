"""Read-only. Trains the site model on within-protein variation only (each protein's own average removed), then tests it on
differences BETWEEN TAU5* variants, where TAU5*'s unknown overall level cancels. Two independent readouts: droplet density
(as contact-strength equivalent) and dilute-phase concentration (log c_sat). Nothing is written, no run is scheduled."""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); import chooser
from sklearn.preprocessing import StandardScaler

def f_(x):
    try: x = float(x); return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError): return np.nan

c = json.load(open("config.json")); df = pd.read_csv("log.csv"); d = chooser.collapse(df)
refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"]); se = chooser.eps_slopes(df, refs, c)
FE = list(chooser.EDIT_F)

print("== c_sat columns available ==")
print("  ", [x for x in d.columns if "csat" in x.lower()] or "none found")
print("   (an error/sd column would let c_sat effects carry error bars; without one they have none)")

def csat_of(v, T):
    r = d[(d.variant == v) & (d.temperature.astype(float) == float(T))]
    return f_(r.iloc[0]["csat_vapor"]) if len(r) and "csat_vapor" in d.columns else np.nan

# ---------------- training rows: single removals in the four training proteins ----------------
eff = chooser.effect_table(df, refs, "train", {}, se); rows = []
for _, r in eff[eff.n_edits == 1].iterrows():
    bb = r.backbone_id; T = float(r["T"]); i, res, sg, new = r.edits[0]
    cm, cw = csat_of(r.variant, T), csat_of(chooser.wt_variant(bb), T)
    ft = chooser.edit_feats(r.wt_seq, i, res, new)
    rows.append(dict(protein=bb, site=i, eps=f_(r.delta_E),
                     dlnc=np.log(cm / cw) if (cm > 0 and cw > 0) else np.nan,
                     **{k: f_(ft.get(k)) for k in FE}))
S = pd.DataFrame(rows)

def within_fit(S, target):
    """Fit on deviations from each protein's own mean, so no protein-level offset can enter."""
    sub = S.dropna(subset=[target] + FE)
    g = sub.protein.to_numpy(); y = sub[target].to_numpy(float)
    X = sub[FE].astype(float).to_numpy()
    yc = y - pd.Series(y).groupby(pd.Series(g)).transform("mean").to_numpy()
    Xc = X - pd.DataFrame(X).groupby(pd.Series(g).values).transform("mean").to_numpy()
    sc = StandardScaler().fit(Xc); Z = sc.transform(Xc)
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(yc)), Z]), yc, rcond=None)
    pred = lambda Xn: (b[0] + sc.transform(Xn - Xc.mean(0) * 0) @ b[1:]) if False else (b[0] + ((Xn - X.mean(0)) / sc.scale_) @ b[1:])
    r2 = 1 - np.sum((b[0] + Z @ b[1:] - yc) ** 2) / np.sum((yc - yc.mean()) ** 2)
    return dict(n=len(sub), proteins=sub.protein.nunique(), r2=r2, beta=dict(zip(FE, b[1:])), pred=pred, Xmean=X.mean(0), scale=sc.scale_)

# ---------------- TAU5* variants ----------------
te = chooser.effect_table(df, {"tau5": refs.get("tau5", ("none", None))}, "test", {}, se)
Tt = refs.get("tau5", ("none", None))[1]
cw5 = csat_of("WT", Tt) if not np.isnan(csat_of("WT", Tt)) else csat_of(chooser.wt_variant("tau5"), Tt)
V = {}
for _, r in te.iterrows():
    rem = [(i, res, new) for i, res, sg, new in r.edits if sg == 1]
    if not rem: continue
    cm = csat_of(r.variant, float(r["T"]))
    V[r.variant] = dict(k=len(rem), seq=r.wt_seq, rem=rem, d_pct=f_(r.delta),
                        dlnc=np.log(cm / cw5) if (cm > 0 and cw5 > 0) else np.nan)

print(f"\nTAU5* WT c_sat = {cw5:.4g} mg/mL; variants with a c_sat value: {sum(np.isfinite(v['dlnc']) for v in V.values())}/{len(V)}")

for target, lab in (("eps", "droplet density (contact-strength equivalent)"), ("dlnc", "dilute-phase concentration (log c_sat)")):
    if S[target].notna().sum() < len(FE) + 4: print(f"\n== {lab}: too few rows, skipped =="); continue
    m = within_fit(S, target)
    print(f"\n== {lab} ==")
    print(f"trained on within-protein variation only: n = {m['n']}, {m['proteins']} proteins, R2 = {m['r2']:.2f}")
    print("  betas: " + ", ".join(f"{k} {v:+.3f}" for k, v in sorted(m["beta"].items(), key=lambda t: -abs(t[1]))))
    psum = {}
    for name, v in V.items():
        X = np.array([[f_(chooser.edit_feats(v["seq"], i, res, new).get(k)) for k in FE] for i, res, new in v["rem"]], float)
        psum[name] = np.nan if not np.isfinite(X).all() else float(np.sum(m["pred"](X)))
    print("\n  Differences between TAU5* variants (TAU5*'s own level cancels, so this is a clean test):")
    print("  | comparison | removals each | measured | predicted |"); print("  |---|---|---|---|")
    pairs = [("R2aroS", "R3aroS"), ("R2aroS", "h2SA"), ("R3aroS", "h3A"), ("R2R3aroS", "R2aroS")]
    for a, b in pairs:
        if a not in V or b not in V: continue
        mv = V[a][target if target == "dlnc" else "d_pct"] - V[b][target if target == "dlnc" else "d_pct"]
        pv = psum.get(a, np.nan) - psum.get(b, np.nan)
        same = "yes" if V[a]["k"] == V[b]["k"] else f"no ({V[a]['k']} vs {V[b]['k']})"
        print(f"  | {a} minus {b} | {same} | {mv:+.3f} | {pv:+.3f} |")
    print("  (for the density readout 'measured' is the percent density change; for c_sat it is log c_sat.")
    print("   A comparison with unequal removals also contains TAU5*'s per-site average, so read those with care.)")
    print("\n  Per-site predictions, to see which sites drive it:")
    for name in ("R2aroS", "R3aroS"):
        if name not in V: continue
        v = V[name]
        for i, res, new in v["rem"]:
            ft = chooser.edit_feats(v["seq"], i, res, new)
            x = np.array([[f_(ft.get(k)) for k in FE]], float)
            p = float(m["pred"](x)[0]) if np.isfinite(x).all() else np.nan
            print(f"    {name:9} {res}{i+1:<4} predicted {p:+.3f}   " +
                  ", ".join(f"{k}={f_(ft.get(k)):+.2f}" for k in ("loc_lam", "loc_ncpr", "end_dist")))
