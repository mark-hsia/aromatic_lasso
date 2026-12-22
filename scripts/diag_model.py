"""Why the Lasso model keeps no features: correlations, OLS with uncertainty, and the same with each protein's mean removed."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); import chooser
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler
c = json.load(open("config.json")); df = pd.read_csv("log.csv")
refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"]); se = chooser.eps_slopes(df, refs, c)
eff = chooser.effect_table(df, refs, "train", {}, se); S = chooser.single_rows(eff, "stickiness")
F = [f for f in chooser.FEATS if S[f].notna().all() and S[f].std() > 0]
y = 100 * S.y.to_numpy(float); X = S[F].astype(float)
print(f"n = {len(S)} single removals, proteins: {S.backbone_id.value_counts().to_dict()}")
print(f"y (% contacts): mean {y.mean():+.2f}, sd {y.std(ddof=1):.2f}; typical measurement error {100*np.nanmedian(np.abs(S.y_err)):.2f}")
pm = S.groupby("backbone_id").y.mean() * 100; print("protein means:", {k: round(v, 2) for k, v in pm.items()}, f"-> between-protein sd {pm.std(ddof=1):.2f}")
yw = y - S.backbone_id.map(pm).to_numpy(float); print(f"within-protein sd of y {yw.std(ddof=1):.2f}")
def ols(Xm, yv, tag):
    Z = StandardScaler().fit_transform(Xm); A = np.column_stack([np.ones(len(yv)), Z])
    b, res, *_ = np.linalg.lstsq(A, yv, rcond=None); dof = max(len(yv) - A.shape[1], 1)
    s2 = float(np.sum((A @ b - yv) ** 2) / dof); cov = s2 * np.linalg.pinv(A.T @ A); se_ = np.sqrt(np.diag(cov))
    r2 = 1 - np.sum((A @ b - yv) ** 2) / np.sum((yv - yv.mean()) ** 2)
    print(f"\n{tag}: OLS on standardized features, R2 = {r2:.2f}, residual sd {np.sqrt(s2):.2f}")
    print(f"  {'feature':14} {'r with y':>9} {'beta':>8} {'± se':>7} {'|beta|/se':>9}")
    for i, f in enumerate(F):
        r = np.corrcoef(Xm[:, i], yv)[0, 1] if np.std(Xm[:, i]) > 0 else np.nan
        print(f"  {f:14} {r:+9.2f} {b[i+1]:+8.2f} {se_[i+1]:7.2f} {abs(b[i+1])/se_[i+1]:9.1f}")
ols(X.to_numpy(), y, "ALL (protein offsets left in)")
ols(X.to_numpy() - X.groupby(S.backbone_id.values).transform("mean").to_numpy(), yw, "WITHIN PROTEIN (each protein's mean removed)")
Z = StandardScaler().fit_transform(X); m = LassoCV(cv=min(5, len(y)), max_iter=200000).fit(Z, y)
alphas = m.alphas_; mse = m.mse_path_.mean(1); amax = np.abs(Z.T @ (y - y.mean())).max() / len(y)
print(f"\nLASSO: chosen alpha {m.alpha_:.3f}; alpha at which the first feature enters {amax:.3f}; CV error at chosen {np.sqrt(mse[alphas == m.alpha_][0]):.2f} vs mean-only {np.sqrt(mse[0]):.2f}")
print("|beta|/se > 2 means the feature is clearly nonzero; within-protein results test the local-only idea directly.")
