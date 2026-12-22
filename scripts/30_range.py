"""Read-only. 1) Repeats the TAU5* variant-difference test with both sides in the same units.
2) Reports how far each TAU5* site lies outside the training range of every feature.
3) Repeats the test using only features whose TAU5* values stay inside the training range.
Nothing is written, no run is scheduled."""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); import chooser

def f_(x):
    try: x = float(x); return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError): return np.nan

c = json.load(open("config.json")); df = pd.read_csv("log.csv"); d = chooser.collapse(df)
refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"]); se = chooser.eps_slopes(df, refs, c)
FE = list(chooser.EDIT_F)
def csat_of(v, T):
    r = d[(d.variant == v) & (d.temperature.astype(float) == float(T))]
    return f_(r.iloc[0]["csat_vapor"]) if len(r) else np.nan

eff = chooser.effect_table(df, refs, "train", {}, se); rows = []
for _, r in eff[eff.n_edits == 1].iterrows():
    bb = r.backbone_id; T = float(r["T"]); i, res, sg, new = r.edits[0]
    cm, cw = csat_of(r.variant, T), csat_of(chooser.wt_variant(bb), T)
    ft = chooser.edit_feats(r.wt_seq, i, res, new)
    rows.append(dict(protein=bb, eps=f_(r.delta_E), dlnc=np.log(cm / cw) if (cm > 0 and cw > 0) else np.nan,
                     **{k: f_(ft.get(k)) for k in FE}))
S = pd.DataFrame(rows)

te = chooser.effect_table(df, {"tau5": refs.get("tau5", ("none", None))}, "test", {}, se)
Tt = refs.get("tau5", ("none", None))[1]
cw5 = next((x for x in (csat_of("WT", Tt), csat_of(chooser.wt_variant("tau5"), Tt)) if np.isfinite(x)), np.nan)
V = {}
for _, r in te.iterrows():
    rem = [(i, res, new) for i, res, sg, new in r.edits if sg == 1]
    if not rem: continue
    cm = csat_of(r.variant, float(r["T"]))
    V[r.variant] = dict(k=len(rem), seq=r.wt_seq, rem=rem, eps=f_(r.delta_E),
                        dlnc=np.log(cm / cw5) if (cm > 0 and cw5 > 0) else np.nan)

# ---------------- 1. how far outside the training range is TAU5*? ----------------
print("== 1. TAU5* sites against the training range (how many spreads outside the training average) ==")
mu, sd = S[FE].mean(), S[FE].std(ddof=1)
print("| feature | training range | TAU5* range | worst TAU5* site (spreads out) |"); print("|---|---|---|---|")
allz = {}
for k in FE:
    vals = [f_(chooser.edit_feats(v["seq"], i, res, new).get(k)) for v in V.values() for i, res, new in v["rem"]]
    z = [(x - mu[k]) / sd[k] if sd[k] else np.nan for x in vals]; allz[k] = max(abs(np.array(z)))
    print(f"| {k} | {S[k].min():+.2f} to {S[k].max():+.2f} | {min(vals):+.2f} to {max(vals):+.2f} | {allz[k]:.1f} |")
IN = [k for k in FE if allz[k] <= 2.0]
print(f"\nfeatures whose TAU5* values stay within 2 spreads of the training data: {IN or 'none'}")
print("A model using only those is interpolating; one using the rest is extrapolating.")

# ---------------- 2. the test, in matching units, with all features and with in-range features only ----------------
def within_fit(target, feats):
    sub = S.dropna(subset=[target] + feats)
    if len(sub) < len(feats) + 4 or sub.protein.nunique() < 2: return None
    g = pd.Series(sub.protein.to_numpy()); y = sub[target].to_numpy(float); X = sub[feats].astype(float).to_numpy()
    yc = y - pd.Series(y).groupby(g).transform("mean").to_numpy()
    Xc = X - pd.DataFrame(X).groupby(g.values).transform("mean").to_numpy()
    sdx = Xc.std(0, ddof=0); sdx[sdx == 0] = 1.0
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(yc)), Xc / sdx]), yc, rcond=None)
    r2 = 1 - np.sum((b[0] + (Xc / sdx) @ b[1:] - yc) ** 2) / np.sum((yc - yc.mean()) ** 2)
    return dict(n=len(sub), r2=r2, feats=feats, b=b, Xm=X.mean(0), sdx=sdx,
                pred=lambda Xn, b=b, Xm=X.mean(0), sdx=sdx: b[0] + ((Xn - Xm) / sdx) @ b[1:])

for target, lab, key in (("eps", "droplet density (contact-strength equivalent, both sides)", "eps"),
                         ("dlnc", "dilute-phase concentration (log c_sat)", "dlnc")):
    print(f"\n== 2. {lab} ==")
    for feats, tag in ((FE, "all features"), (IN, "in-range features only")):
        if not feats: print(f"  {tag}: none available"); continue
        m = within_fit(target, feats)
        if m is None: print(f"  {tag}: too few rows"); continue
        ps = {}
        for name, v in V.items():
            X = np.array([[f_(chooser.edit_feats(v["seq"], i, res, new).get(k)) for k in feats] for i, res, new in v["rem"]], float)
            ps[name] = float(np.sum(m["pred"](X))) if np.isfinite(X).all() else np.nan
        print(f"  {tag}: trained n = {m['n']}, within-protein R2 = {m['r2']:.2f}")
        print("  | comparison | measured | predicted | same direction |"); print("  |---|---|---|---|")
        for a, b in (("R2aroS", "R3aroS"), ("R3aroS", "h3A"), ("R2aroS", "h2SA")):
            if a not in V or b not in V: continue
            mv = f_(V[a][key]) - f_(V[b][key]); pv = ps.get(a, np.nan) - ps.get(b, np.nan)
            ok = "–" if not (np.isfinite(mv) and np.isfinite(pv)) else ("yes" if mv * pv > 0 else "no")
            note = "" if V[a]["k"] == V[b]["k"] else f" ({V[a]['k']} vs {V[b]['k']} removals)"
            print(f"  | {a} − {b}{note} | {mv:+.3f} | {pv:+.3f} | {ok} |")

# ---------------- 3. can c_sat get error bars from what is already on disk? ----------------
print("\n== 3. c_sat uncertainty audit ==")
print("  columns:", [x for x in d.columns if "csat" in x.lower()])
wt = d[(d.variant.isin([chooser.wt_variant(b) for b in c["backbones"]]))]
print("  WT c_sat values and the detection floor reported with them:")
for _, r in wt.iterrows():
    if "csat_floor" in d.columns:
        print(f"    {r.variant:12} T={r.temperature:>5} c_sat={f_(r['csat_vapor']):.4g}  floor={f_(r['csat_floor']):.4g}"
              + ("   <-- at or below the floor, treat as unresolved" if f_(r['csat_vapor']) <= f_(r['csat_floor']) else ""))
print("  rows whose c_sat sits at or below its floor (these cannot carry a real log change):")
if "csat_floor" in d.columns:
    bad = d[(d.csat_vapor.apply(f_) <= d.csat_floor.apply(f_)) & d.variant.notna()]
    print("   ", len(bad), "of", len(d), "harvested rows;", sorted(set(bad.variant))[:12])
