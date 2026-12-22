"""Local vs global (protein-wide) Lasso features: held-out-protein error, kept features, TAU5* predictions. Read-only."""
import sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts"); import chooser
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
c = json.load(open("config.json")); df = pd.read_csv("log.csv")
refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"]); se = chooser.eps_slopes(df, refs, c)
eff = chooser.effect_table(df, refs, "train", {}, se); S = chooser.single_rows(eff, "stickiness")
te = chooser.effect_table(df, {"tau5": refs["tau5"]}, "test", {}, se)
SETS = {"average only": [], "local only": list(chooser.EDIT_F), "global only": list(chooser.CTX_ALL), "local + global": list(chooser.EDIT_F) + list(chooser.CTX_ALL)}
NM = {"FUS_LCD": "FUS", "A1_LCD": "A1", "TDP43_CTD": "TDP43", "DDX4_N1": "DDX4"}
def fitp(tr, feats, na=200):
    y = tr.y.to_numpy(float)
    if not feats: return lambda X: np.full(len(X), y.mean()), {}
    X = tr[feats].astype(float).to_numpy(); sc = StandardScaler().fit(X)
    m = LassoCV(cv=chooser.group_cv(tr.backbone_id.to_numpy(), len(y)), max_iter=200000, **chooser._NA(na)).fit(sc.transform(X), y)
    return (lambda Z: m.predict(sc.transform(Z))), {f: v for f, v in zip(feats, m.coef_) if abs(v) > 1e-10}
def tau5(pred, feats):
    out = {}
    for _, r in te.iterrows():
        tot = 0.0
        for i, res, sg, new in r.edits:
            f = chooser.edit_feats(r.wt_seq, i, res, new); f.update({k: r[k] for k in chooser.CTX_ALL})
            x = np.array([[f[k] for k in feats]], float) if feats else np.zeros((1, 0))
            tot += sg * float(pred(x)[0])
        out[r.variant] = (100 * r.delta, 100 * tot * r.slope_E / r.rho_wt if np.isfinite(r.slope_E) else np.nan)
    return out
print(f"{len(S)} single removals: " + ", ".join(f"{NM.get(k, k)} {v}" for k, v in S.backbone_id.value_counts().items()) + f" | TAU5* sensitivity {'measured' if se.get('tau5', {}).get('status') == 'ok' else 'missing'}")
prots = list(S.backbone_id.unique()); rows = []
for name, feats in SETS.items():
    feats = [f for f in feats if S[f].notna().all() and S[f].std() > 0]
    err, per = [], {}
    for b in prots:
        tr, ho = S[S.backbone_id != b], S[S.backbone_id == b]
        if len(tr) < 5 or tr.backbone_id.nunique() < 2: continue   # same rule as the main model
        pr, _ = fitp(tr, feats, 100); d = pr(ho[feats].astype(float).to_numpy() if feats else np.zeros((len(ho), 0))) - ho.y.to_numpy(float)
        per[b] = 100 * np.sqrt(np.mean(d ** 2)); err += list(d)
    pr, kept = fitp(S, feats); t = tau5(pr, feats)
    rows.append((name, 100 * np.sqrt(np.mean(np.square(err))) if err else float('nan'), per, kept, t))
hdr = "| model | held-out RMSE (% contacts) | " + " | ".join(NM.get(b, b) for b in prots) + " | features kept (standardized β, % contacts) |"
print("\n" + hdr + "\n|" + "---|" * (3 + len(prots)))
for name, r, per, kept, t in rows:
    print(f"| {name} | {r:.2f} | " + " | ".join(f"{per[b]:.2f}" if b in per else "–" for b in prots) + " | " + (", ".join(f"{k} {100*v:+.2f}" for k, v in sorted(kept.items(), key=lambda x: -abs(x[1]))) or "none") + " |")
V = [v for v in ("R2aroS", "R3aroS", "R2R3aroS", "allAroSH", "C404Y", "h2SA", "h3A") if v in rows[0][4]]
print("\nTAU5* density change (%):\n| model | " + " | ".join(V) + " | RMSE |\n|" + "---|" * (len(V) + 2))
print("| measured | " + " | ".join(f"{rows[0][4][v][0]:+.1f}" for v in V) + " | |")
for name, _, _, _, t in rows:
    e = [t[v][1] - t[v][0] for v in V if np.isfinite(t[v][1])]
    print(f"| {name} | " + " | ".join(f"{t[v][1]:+.1f}" if np.isfinite(t[v][1]) else "–" for v in V) + (f" | {np.sqrt(np.mean(np.square(e))):.1f} |" if e else " | – |"))
