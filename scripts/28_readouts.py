"""Read-only: compare ways of expressing an aromatic-removal effect, and test the site features against each one.
Nothing is written and no run is scheduled. Usage: python scripts/28_readouts.py"""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); import chooser
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

NM = {"FUS_LCD": "FUS", "A1_LCD": "A1", "TDP43_CTD": "TDP43", "DDX4_N1": "DDX4", "tau5": "TAU5*"}
def f_(x):
    try: x = float(x); return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError): return np.nan

c = json.load(open("config.json")); df = pd.read_csv("log.csv")
refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"])
se = chooser.eps_slopes(df, refs, c); mg = chooser.margins(df, refs, c)
eff = chooser.effect_table(df, refs, "train", {}, se)
d = chooser.collapse(df)
csat_col = "csat_vapor" if "csat_vapor" in d.columns else next((x for x in d.columns if "csat" in x), None)

# ---------------- build one row per single removal, with every readout ----------------
rows = []
for _, r in eff[eff.n_edits == 1].iterrows():
    bb = r.backbone_id; T = float(r["T"]); i, res, sg, new = r.edits[0]
    rec = dict(protein=bb, site=i + 1, res=res, status=str(r.status),
               pct=f_(r.delta), pct_err=f_(r.delta_err), eps=f_(r.delta_E), eps_err=f_(r.delta_E_err))
    g = mg.get(bb, {})
    rec["marg"] = rec["eps"] / g["margin"] if (g.get("status") == "ok" and np.isfinite(rec["eps"])) else np.nan
    rec["marg_err"] = abs(rec["eps_err"] / g["margin"]) if (g.get("status") == "ok" and np.isfinite(rec["eps_err"])) else np.nan
    if csat_col:
        mu = d[(d.variant == r.variant) & (d.temperature.astype(float) == T)]
        wt = d[(d.variant == chooser.wt_variant(bb)) & (d.temperature.astype(float) == T)]
        if len(mu) and len(wt):
            cm, cw = f_(mu.iloc[0][csat_col]), f_(wt.iloc[0][csat_col])
            rec["csat_mut"], rec["csat_wt"] = cm, cw
            rec["dlnc"] = np.log(cm / cw) if (cm > 0 and cw > 0) else np.nan
    try:
        ft = chooser.edit_feats(r.wt_seq, i, res, new)
        for k in chooser.EDIT_F: rec[k] = f_(ft.get(k))
    except Exception as e:
        print(f"  (features unavailable for {r.variant}: {e})")
    rows.append(rec)
S = pd.DataFrame(rows)
print(f"single removals in hand: {len(S)} — " + ", ".join(f"{NM.get(k,k)} {v}" for k, v in S.protein.value_counts().items()))

READ = [("pct", "pct_err", "percent density change (no normalization)"),
        ("eps", "eps_err", "contact-strength equivalent (current target)"),
        ("marg", "marg_err", "fraction of the protein's margin consumed"),
        ("dlnc", None, "log change in dilute-phase concentration")]

# ---------------- 1. does the readout keep site-to-site variation? ----------------
print("\n== 1. spread of each readout ==")
print("| readout | n | between-protein sd | within-protein sd | median error bar | within/error |")
print("|---|---|---|---|---|---|")
for k, ke, lab in READ:
    if k not in S.columns: print(f"| {lab} | 0 | – | – | – | – |"); continue
    x = S[[k, "protein"] + ([ke] if ke and ke in S.columns else [])].dropna(subset=[k])
    if len(x) < 4: print(f"| {lab} | {len(x)} | too few | | | |"); continue
    pm = x.groupby("protein")[k].mean(); wi = x[k] - x.protein.map(pm)
    be = pm.std(ddof=1) if len(pm) > 1 else np.nan
    er = np.nanmedian(np.abs(x[ke])) if (ke and ke in x.columns) else np.nan
    print(f"| {lab} | {len(x)} | {be:.3f} | {wi.std(ddof=1):.3f} | {'–' if not np.isfinite(er) else f'{er:.3f}'} | "
          f"{'–' if not np.isfinite(er) or er == 0 else f'{wi.std(ddof=1)/er:.1f}'} |")
print("within/error above ~2 means the site-to-site differences are bigger than the measurement noise.")

# ---------------- 2. per-protein means, to see what each readout does to protein differences ----------------
print("\n== 2. per-protein mean of each readout ==")
ps = [p for p in S.protein.unique()]
print("| readout | " + " | ".join(NM.get(p, p) for p in ps) + " | ratio max/min |")
print("|---" * (len(ps) + 2) + "|")
for k, _, lab in READ:
    if k not in S.columns: continue
    m = S.groupby("protein")[k].mean()
    vals = [m.get(p, np.nan) for p in ps]; fin = [abs(v) for v in vals if np.isfinite(v) and v != 0]
    print(f"| {lab} | " + " | ".join("–" if not np.isfinite(v) else f"{v:+.3f}" for v in vals) +
          f" | {'–' if len(fin) < 2 else f'{max(fin)/min(fin):.1f}x'} |")

# ---------------- 3. features tested within protein (each protein's own mean removed) ----------------
def within_ols(y, X, groups):
    y = pd.Series(np.asarray(y, float)); cols = list(X.columns)
    X = pd.DataFrame(np.asarray(X, float), columns=cols); g = pd.Series(np.asarray(groups))
    yc = y - g.map(y.groupby(g).mean()); Xc = X - X.groupby(g.values).transform("mean")
    Z = StandardScaler().fit_transform(Xc.to_numpy())
    A = np.column_stack([np.ones(len(yc)), Z]); dof = max(len(yc) - A.shape[1] - g.nunique() + 1, 1)
    b, *_ = np.linalg.lstsq(A, yc.to_numpy(float), rcond=None)
    rss = float(np.sum((A @ b - yc.to_numpy(float)) ** 2)); s2 = rss / dof
    seb = np.sqrt(np.diag(s2 * np.linalg.pinv(A.T @ A)))
    tss = float(np.sum((yc - yc.mean()) ** 2)); return b, seb, (1 - rss / tss if tss > 0 else np.nan), np.sqrt(s2)

print("\n== 3. do the site features explain variation WITHIN each protein? ==")
print("(each protein's own average is removed first, so protein-level scale cannot help or hurt)")
for k, _, lab in READ:
    if k not in S.columns: continue
    sub = S.dropna(subset=[k] + list(chooser.EDIT_F))
    if len(sub) < len(chooser.EDIT_F) + 4: print(f"\n{lab}: only {len(sub)} usable rows, skipped"); continue
    b, seb, r2, resid = within_ols(sub[k], sub[list(chooser.EDIT_F)].astype(float), sub.protein.to_numpy())
    print(f"\n{lab}: n = {len(sub)}, {sub.protein.nunique()} proteins, within-protein R2 = {r2:.2f}, residual sd = {resid:.3f}")
    print("  | feature | beta | +/- se | |beta|/se |"); print("  |---|---|---|---|")
    for j, fn in enumerate(chooser.EDIT_F):
        print(f"  | {fn} | {b[j+1]:+.3f} | {seb[j+1]:.3f} | {abs(b[j+1])/seb[j+1] if seb[j+1] else np.nan:.1f} |")
print("\n|beta|/se above 2 means that feature is clearly different from zero.")

# ---------------- 4. how the penalty is chosen: random folds vs protein folds ----------------
print("\n== 4. Lasso penalty, random folds vs protein-wise folds ==")
for k, _, lab in READ:
    if k not in S.columns: continue
    sub = S.dropna(subset=[k] + list(chooser.EDIT_F))
    if len(sub) < 8 or sub.protein.nunique() < 2: continue
    X = StandardScaler().fit_transform(sub[list(chooser.EDIT_F)].astype(float).to_numpy()); y = sub[k].to_numpy(float)
    out = []
    for tag, cv in (("random", min(5, len(y))), ("by protein", chooser.group_cv(sub.protein.to_numpy(), len(y)))):
        m = LassoCV(cv=cv, max_iter=200000, **chooser._NA(200)).fit(X, y)
        out.append(f"{tag} alpha {m.alpha_:.3g}, kept {sum(abs(m.coef_) > 1e-10)}/{len(chooser.EDIT_F)}")
    print(f"  {lab}: " + " | ".join(out))

# ---------------- 5. c_sat: how many removals are above the detection floor ----------------
if "csat_mut" in S.columns:
    print("\n== 5. dilute-phase concentration (c_sat) per removal ==")
    ok = S.dropna(subset=["csat_mut"])
    print(f"  rows with a c_sat value: {len(ok)} of {len(S)}; non-zero in the mutant: {(ok.csat_mut > 0).sum()}; "
          f"non-zero in both mutant and WT: {int(((ok.csat_mut > 0) & (ok.csat_wt > 0)).sum())}")
    for p, grp in ok.groupby("protein"):
        nz = grp[grp.csat_mut > 0]
        print(f"  {NM.get(p, p):6} WT c_sat {grp.csat_wt.iloc[0]:.3g} mg/mL; mutants above zero: {len(nz)}/{len(grp)}"
              + (f"; range {nz.csat_mut.min():.3g}–{nz.csat_mut.max():.3g}" if len(nz) else ""))
    print("  c_sat is the protein left outside the droplet. If most mutants read zero, the boxes are too small to")
    print("  resolve it and this readout cannot be used; if many read non-zero, it is an independent check on the density one.")
