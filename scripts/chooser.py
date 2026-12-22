"""Aromatic-Agents model (v2): per-aromatic effect at each backbone's own reference temperature.
Target: fractional change of dense-phase density on removing one aromatic, delta = (rho_mut - rho_WT) / rho_WT,
measured at T_ref(backbone) = highest T in ref_T_candidates where the WT is well condensed (slab, c_sat/rho < ratio).
Features: the edit (position, identity, local sequence context) + the host backbone (global context).
Multi-edit variants (pairs, TAU5* groups) are predicted as the sum of per-edit effects; pairs measure non-additivity."""
import inspect, functools, numpy as np, pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
_NA = (lambda n: {"n_alphas": n}) if "n_alphas" in inspect.signature(LassoCV).parameters else (lambda n: {"alphas": n})
AROM, POS, NEG, WIN = set("FWY"), set("KR"), set("DE"), 7
EDIT_F = ["end_dist", "lam_self", "loc_lam", "d_near_aro", "loc_ncpr"]   # merged set; loc_aro, n_R, n_K, n_DE, d_omega_aro still computed for one-at-a-time tests
LAM = {}   # WT sequence -> {residue letter: HPS-T lambda at that backbone's T_ref}
def _root():
    import os; return os.environ.get("AA_ROOT", os.getcwd())
def lam_for(bb, T, seq):
    """Stickiness per residue type at T, read from the backbone's own HPS-T system; cached in data/lambda_cache.json."""
    import os, json
    if seq in LAM: return LAM[seq]
    path = os.path.join(_root(), "data", "lambda_cache.json"); key = f"{bb}@{float(T):.1f}"
    try: cache = json.load(open(path))
    except Exception: cache = {}
    if key not in cache:
        try:
            import hps_lambda
            c = json.load(open(os.path.join(_root(), "config.json"))); meta = json.load(open(os.path.join(_root(), "inputs", f"build_meta_{c['salt_tag']}.json")))
            v = meta["variants"][wt_variant(bb)]
            cache[key] = hps_lambda.residue_lambdas(os.path.join(_root(), v["systems"][f"{float(T)}"]["path"]), v["sequence"])[0]
            os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(cache, open(path + ".tmp", "w"), indent=1); os.replace(path + ".tmp", path)
        except Exception: return None
    LAM[seq] = cache[key]; return LAM[seq]
CTX_ALL = ["ctx_aro_frac", "ctx_omega_aro", "ctx_ncpr", "ctx_kappa", "ctx_scd", "ctx_length", "ctx_hydropathy", "ctx_rg_mean_nm", "ctx_wt_dilute_ratio"]
def _cfg_list(key, default):
    try:
        import json as _j, os as _o
        v = _j.load(open(_o.path.join(_o.environ.get("AA_ROOT", _o.getcwd()), "config.json"))).get(key, default)
        return [f for f in v if f in CTX_ALL]
    except Exception: return list(default)
CTX_F = _cfg_list("context_features", CTX_ALL)          # protein-wide features used by the model (config; all recorded regardless)
PAIR_CTX = _cfg_list("pair_context_features", ["ctx_aro_frac", "ctx_omega_aro"])
FEATS = EDIT_F + CTX_F
PROP_F = ["frac_pos", "end_dist", "is_W", "is_Y", "loc_aro", "loc_ncpr", "d_omega_aro", "n_edits", "sep"] + CTX_ALL
PAIR_F = ["inv_sep", "aro_between", "n_W", "mean_loc_ncpr", "frac_removed"] + PAIR_CTX
@functools.lru_cache(maxsize=None)
def omega(seq):
    """Martin 2020 aromatic patterning (localcider kappa over F/W/Y); NaN when undefined (no aromatics)."""
    if not any(a in AROM for a in seq): return np.nan
    from localcider.sequenceParameters import SequenceParameters
    return float(SequenceParameters(seq).get_kappa_X(["F", "W", "Y"]))
def wt_variant(bb): return "WT" if bb == "tau5" else bb
def _f(x):
    try: x = float(x); return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError): return np.nan
def collapse(df):
    """Merge replicate runs of the same variant and temperature: mean density, standard error (never below the per-run error / sqrt(n))."""
    if "rep" not in df.columns or not df.duplicated(["variant", "temperature"]).any(): return df
    out = []
    for _, g in df.groupby(["variant", "temperature"], sort=False):
        r = g.iloc[0].copy(); r["n_rep"] = len(g)
        ok = g[g.status.astype(str) == "done"]
        if len(g) > 1 and len(ok):
            x = ok.rho_dense_core.astype(float); e = ok.rho_dense_core_err.astype(float)
            r["rho_dense_core"] = float(x.mean()); r["csat_vapor"] = float(ok.csat_vapor.astype(float).mean()); r["status"] = "done"
            r["rho_dense_core_err"] = float(max(x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0, e.mean() / np.sqrt(len(x))))
        out.append(r)
    return pd.DataFrame(out).reset_index(drop=True)
def ref_temps(df, c, backbones):
    """backbone -> ('ref', T) | ('need', T) | ('none', None)."""
    df = collapse(df); out = {}
    for bb in backbones:
        wt = df[df.variant == wt_variant(bb)]; res = ("none", None)
        for T in c["ref_T_candidates"]:
            r = wt[wt.temperature.astype(float) == float(T)]
            if r.empty: res = ("need", T); break
            r = r.iloc[0]; rho, cs = _f(r.rho_dense_core), _f(r.csat_vapor)
            if str(r.status) == "done" and np.isfinite(rho) and rho > 0 and (0.0 if np.isnan(cs) else cs) / rho < c["condensed_ratio"]:
                res = ("ref", T); break
        out[bb] = res
    return out
def slope_T(T, c):
    cands = list(c["ref_T_candidates"]); i = cands.index(T)
    return cands[i + 1] if i + 1 < len(cands) else cands[i - 1]
def slopes(df, refs, c):
    """backbone -> dict(T2, slope [mg/mL per K, |drho/dT|], status ok|need|flat). Susceptibility of the WT at T_ref."""
    d = collapse(df); out = {}
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        T2 = slope_T(T, c); w = d[(d.variant == wt_variant(bb)) & (d.temperature.astype(float) == float(T))]
        if w.empty: continue
        seq = w.iloc[0].sequence; r2 = d[(d.sequence == seq) & (d.temperature.astype(float) == float(T2)) & (d.status.astype(str) == "done")]
        if r2.empty: out[bb] = dict(T2=T2, slope=np.nan, status="need"); continue
        sl = abs(_f(w.iloc[0].rho_dense_core) - _f(r2.iloc[0].rho_dense_core)) / abs(T - T2)
        out[bb] = dict(T2=T2, slope=sl, status="ok" if sl >= c.get("min_slope", 0.2) else "flat")
    return out
def eps_name(bb, c, scale=None):
    sc = float(c.get("eps_scale", 1.02)) if scale is None else float(scale)
    return ("tau5_" if bb == "tau5" else bb + "_") + f"eps{int(round(100 * sc))}"
def margins(df, refs, c):
    """Stickiness margin = fractional weakening of ALL contacts at T_ref that dissolves the WT droplet, bracketed by runs.
    Returns per backbone: points [(weakening, rho, dissolved)], margin, err (half bracket), status ok|need|extend|beyond, next scales to run."""
    d = collapse(df); out = {}
    scales = sorted({float(x) for x in c.get("margin_scales", [0.95, 0.90, 0.85])}, reverse=True)
    step, wmax, cut = float(c.get("margin_extend_step", 0.10)), float(c.get("margin_max_weakening", 0.5)), float(c.get("dissolved_ratio", 0.1))
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        pre = ("tau5_" if bb == "tau5" else bb + "_") + "eps"; pts = []
        for V in d.variant.astype(str).unique():
            if not V.startswith(pre): continue
            try: sc = int(V[len(pre):]) / 100.0
            except ValueError: continue
            if sc >= 1: continue
            r = d[(d.variant == V) & (d.temperature.astype(float) == float(T))]
            if r.empty: continue
            r = r.iloc[0]; rho, cs = _f(r.rho_dense_core), _f(r.csat_vapor)
            dis = str(r.status) != "done" or not np.isfinite(rho) or rho <= 0 or (0.0 if np.isnan(cs) else cs) / rho > cut
            pts.append((round(1 - sc, 4), rho, bool(dis)))
        pts.sort(); res = dict(points=pts, margin=np.nan, err=np.nan, status="need", next=[])
        diss = [w for w, _, x in pts if x]
        if diss:
            hi = min(diss); lo = max([0.0] + [w for w, _, x in pts if not x and w < hi])
            res.update(margin=(lo + hi) / 2, err=(hi - lo) / 2, status="ok")
            tol = float(c.get("margin_tol", 0.01)); mid = round((lo + hi) / 2 * 100) / 100
            if hi - lo > tol + 1e-9 and lo + 1e-9 < mid < hi - 1e-9 and mid not in {w for w, _, _ in pts}:
                res["next"] = [round(1 - mid, 4)]          # bisect in whole percents until the bracket is <= margin_tol
        else:
            done_w = {w for w, _, _ in pts}; todo = [round(1 - sc, 4) for sc in scales if round(1 - sc, 4) not in done_w]
            if not todo:
                nxt = round(max(done_w) + step, 4)
                todo = [nxt] if nxt <= wmax + 1e-9 else []
                res["status"] = "extend" if todo else "beyond"
            res["next"] = [round(1 - w, 4) for w in todo]
        out[bb] = res
    return out
def eps_curve_for(points):
    """Fit rho(eps) through [(eps, rho, err)] (eps = 1 is the WT): quadratic with >=3 points, linear with 2, in u = eps - 1.
    Returns coefficients (a, b, cq), the slope at eps = 1, and the fitted eps range; None if not usable (non-monotone or <2 points)."""
    P = sorted((float(e), float(r)) for e, r, _ in points if np.isfinite(r) and r > 0)
    if len(P) < 2: return None
    u = np.array([e - 1 for e, _ in P]); y = np.array([r for _, r in P])
    deg = 2 if len(P) >= 3 else 1
    co = np.polyfit(u, y, deg); cq = float(co[0]) if deg == 2 else 0.0
    b = float(co[-2]); a = float(co[-1])
    g = b + 2 * cq * u                                    # slope over the fitted range
    if b <= 0 or np.any(g <= 0): return None               # must increase with contact strength everywhere measured
    return dict(a=a, b=b, cq=cq, slope=b, u_lo=float(u.min()), u_hi=float(u.max()), n_points=len(P),
                points=[[e, r] for e, r in P], rmse=float(np.sqrt(np.mean((np.polyval(co, u) - y) ** 2))))
def eps_of_rho(cv, rho):
    """Invert rho(eps): the contact-strength change (as a fraction) that would give this density. Linear outside the fitted range."""
    if cv is None or not np.isfinite(rho): return np.nan, np.nan
    a, b, q = cv["a"], cv["b"], cv["cq"]; d = rho - a
    if abs(q) < 1e-12: u = d / b
    else:
        disc = b * b + 4 * q * d
        if disc < 0: return np.nan, np.nan
        u = (-b + np.sqrt(disc)) / (2 * q)
        if not (cv["u_lo"] - 0.25 <= u <= cv["u_hi"] + 0.25): u = (-b - np.sqrt(disc)) / (2 * q)
    lo, hi = cv["u_lo"] - 1e-9, cv["u_hi"] + 1e-9
    if u < lo or u > hi:                                   # outside the measured range: straight line from the nearer end
        ue = lo if u < lo else hi; g = b + 2 * q * ue; u = ue + (rho - (a + b * ue + q * ue * ue)) / g
    g = b + 2 * q * u
    return float(u), float(g)
def eps_slopes(df, refs, c):
    """Stickiness response of each WT at T_ref: rho(eps) fitted through the WT run (eps = 1), the +eps_scale run and every margin run that still has a droplet."""
    d = collapse(df); out = {}
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        w = d[(d.variant == wt_variant(bb)) & (d.temperature.astype(float) == float(T))]
        if w.empty: continue
        pre = ("tau5_" if bb == "tau5" else bb + "_") + "eps"
        pts = [(1.0, _f(w.iloc[0].rho_dense_core), _f(w.iloc[0].rho_dense_core_err))]
        for _, r in d[(d.temperature.astype(float) == float(T)) & d.variant.astype(str).str.startswith(pre)].iterrows():
            try: sc = int(str(r.variant)[len(pre):]) / 100.0
            except ValueError: continue
            rho, cs = _f(r.rho_dense_core), _f(r.csat_vapor)
            if str(r.status) != "done" or not np.isfinite(rho) or rho <= 0: continue
            if (0.0 if np.isnan(cs) else cs) / rho > float(c.get("dissolved_ratio", 0.1)): continue   # dissolved: not on the curve
            pts.append((sc, rho, _f(r.rho_dense_core_err)))
        wmc = float(c.get("curve_max_weakening", 1.0))
        pts = [x for x in pts if (1 - float(x[0])) <= wmc + 1e-9]   # slope at full strength: ignore points past a collapse
        cv = eps_curve_for(pts)
        V = eps_name(bb, c)
        if cv is None:
            out[bb] = dict(slope=np.nan, status="need" if len(pts) < 2 else "flat", variant=V, T=T, curve=None, n_points=len(pts))
        else:
            out[bb] = dict(slope=cv["slope"], status="ok", variant=V, T=T, curve=cv, n_points=cv["n_points"])
    return out
def swap_table(df, refs, sl=None, se=None):
    """Aromatic identity swaps (F<->Y etc., variants named *_X_*), effect vs WT at T_ref, in all units."""
    d = collapse(df); out = []
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        w = d[(d.variant == wt_variant(bb)) & (d.temperature.astype(float) == float(T))]
        if w.empty: continue
        rw = _f(w.iloc[0].rho_dense_core); sK = (sl or {}).get(bb, {}).get("slope", np.nan); sE = (se or {}).get(bb, {}).get("slope", np.nan)
        for _, r in d[(d.backbone_id == bb) & (d.temperature.astype(float) == float(T)) & d.variant.astype(str).str.contains("_X_")].iterrows():
            rho = _f(r.rho_dense_core); ok = str(r.status) == "done" and np.isfinite(rho); sub = str(r.get("subs", ""))
            out.append(dict(variant=r.variant, backbone_id=bb, T=T, subs=sub, pos=int(sub[1:-1]) - 1 if len(sub) > 2 else -1, status=r.status,
                            delta=(rho - rw) / rw if ok else np.nan, delta_K=(rho - rw) / sK if ok and np.isfinite(sK) else np.nan,
                            delta_E=(rho - rw) / sE if ok and np.isfinite(sE) and sE > 0 else np.nan))
    return out
def edits(wt, mut):
    e = []
    for i, (a, b) in enumerate(zip(wt, mut)):
        if a == b: continue
        if a in AROM and b not in AROM: e.append((i, a, 1, b))
        elif b in AROM and a not in AROM: e.append((i, b, -1, b))
    return e
def edit_feats(seq, i, res, new=None):
    L = len(seq); lo, hi = max(0, i - WIN), min(L, i + WIN + 1); w = seq[lo:hi]; n = hi - lo
    own = 1 if seq[i] in AROM else 0; lam = LAM.get(seq); nb = [a for k, a in enumerate(w) if lo + k != i]
    near = min([abs(k - i) for k, a in enumerate(seq) if a in AROM and k != i] or [30])
    return {"frac_pos": i / L, "end_dist": min(i, L - 1 - i) / L, "is_W": float(res == "W"), "is_Y": float(res == "Y"),
            "loc_aro": (sum(a in AROM for a in w) - own) / max(n - 1, 1), "loc_ncpr": (sum(a in POS for a in w) - sum(a in NEG for a in w)) / n,
            "d_omega_aro": (omega(seq[:i] + new + seq[i + 1:]) - omega(seq)) if new else np.nan,
            "lam_self": float(lam.get(res, np.nan)) if lam else np.nan,
            "loc_lam": float(np.mean([lam.get(a, np.nan) for a in nb])) if (lam and nb) else np.nan,
            "d_near_aro": float(min(near, 30)), "n_R": sum(a == "R" for a in nb) / max(len(nb), 1), "n_K": sum(a == "K" for a in nb) / max(len(nb), 1),
            "n_DE": sum(a in NEG for a in nb) / max(len(nb), 1)}
def ctx(wtrow):
    d = {k: _f(wtrow.get(k[4:], np.nan)) for k in CTX_ALL if k != "ctx_wt_dilute_ratio"}
    rho, cs = _f(wtrow.get("rho_dense_core")), _f(wtrow.get("csat_vapor"))
    d["ctx_wt_dilute_ratio"] = ((0.0 if np.isnan(cs) else cs) / rho) if np.isfinite(rho) and rho > 0 else np.nan
    return d
def effect_table(df, refs, split, sl=None, se=None):
    df = collapse(df); rows = []; sl = sl or {}; se = se or {}
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        sub = df[(df.backbone_id == bb) & (df.temperature.astype(float) == float(T)) & (df.split == split)]
        wt = sub[sub.variant == wt_variant(bb)]
        if wt.empty: continue
        w = wt.iloc[0]; c0 = ctx(w); lam_for(bb, T, w.sequence)
        for _, r in sub[sub.variant != wt_variant(bb)].iterrows():
            E = edits(w.sequence, r.sequence)
            if not E: continue
            rho, rw, er, ew = _f(r.rho_dense_core), _f(w.rho_dense_core), _f(r.rho_dense_core_err), _f(w.rho_dense_core_err)
            ok = str(r.status) == "done" and np.isfinite(rho)
            d = (rho - rw) / rw if ok else np.nan
            de = float(np.sqrt((er / rw) ** 2 + (rho * ew / rw ** 2) ** 2)) if ok and np.isfinite(er) and np.isfinite(ew) else np.nan
            s_b = sl.get(bb, {}).get("slope", np.nan) if sl.get(bb, {}).get("status") == "ok" else np.nan
            cvb = se.get(bb, {}).get("curve") if se.get(bb, {}).get("status") == "ok" else None
            u_e, g_e = eps_of_rho(cvb, rho) if (ok and cvb) else (np.nan, np.nan)
            rows.append(dict(variant=r.variant, backbone_id=bb, T=T, subs=r.get("subs", ""), status=r.status, n_edits=len(E), edits=E,
                             wt_seq=w.sequence, delta=d, delta_err=de, rho_wt=rw, slope=s_b, slope_E=(cvb or {}).get("slope", np.nan),
                             delta_E=u_e, delta_E_err=(np.sqrt(er ** 2 + ew ** 2) / g_e) if (np.isfinite(g_e) and np.isfinite(er) and np.isfinite(ew)) else np.nan,
                             delta_K=(rho - rw) / s_b if ok and np.isfinite(s_b) else np.nan,
                             delta_K_err=np.sqrt(er ** 2 + ew ** 2) / s_b if ok and np.isfinite(s_b) and np.isfinite(er) and np.isfinite(ew) else np.nan, **c0))
    return pd.DataFrame(rows)
def single_rows(eff, mode="kelvin"):
    rows = []; col = {"kelvin": "delta_K", "stickiness": "delta_E"}.get(mode, "delta"); ecol = col + "_err"
    for _, r in eff.iterrows():
        if r.n_edits != 1 or not np.isfinite(r[col]): continue
        i, res, sg, new = r.edits[0]; f = edit_feats(r.wt_seq, i, res, new); f.update({k: r[k] for k in CTX_ALL})
        f.update(variant=r.variant, backbone_id=r.backbone_id, y=sg * r[col], y_err=r[ecol]); rows.append(f)
    return pd.DataFrame(rows)
def group_cv(groups, n, kmax=5):
    """Cross-validation folds that keep each protein whole, so the penalty is not tuned on within-protein variance."""
    g = np.asarray(groups); uq = list(dict.fromkeys(g.tolist()))
    if len(uq) < 2: return min(5, max(2, n))
    k = min(kmax, len(uq)); out = []
    for i in range(k):
        te = np.isin(g, [u for j, u in enumerate(uq) if j % k == i])
        if te.any() and (~te).any(): out.append((np.where(~te)[0], np.where(te)[0]))
    return out or min(5, max(2, n))
def fit(S, notes, feats_all=None, label="effect"):
    feats_all = feats_all or FEATS
    feats = [f for f in feats_all if len(S) and f in S.columns and S[f].notna().all()] or feats_all
    need = len(feats) + 2
    if len(S) < need: notes.append(f"{label} model: {len(S)} {'single-edit' if label == 'effect' else 'pair'} rows at reference T; needs {need} to fit"); return None
    X = S[feats].astype(float).to_numpy(); y = S.y.to_numpy(float); sc = StandardScaler().fit(X)
    m = LassoCV(cv=group_cv(S.backbone_id.to_numpy(), len(S)), max_iter=200000, **_NA(200)).fit(sc.transform(X), y)
    err, base = [], []
    for b in S.backbone_id.unique():
        tr = (S.backbone_id != b).to_numpy()
        if tr.sum() < 5 or S[tr].backbone_id.nunique() < 2: continue
        s2 = StandardScaler().fit(X[tr]); m2 = LassoCV(cv=group_cv(S.backbone_id.to_numpy()[tr], int(tr.sum())), max_iter=200000, **_NA(100)).fit(s2.transform(X[tr]), y[tr])
        err += list(m2.predict(s2.transform(X[~tr])) - y[~tr]); base += list(y[tr].mean() - y[~tr])
    rm = lambda e: float(np.sqrt(np.mean(np.square(e)))) if e else None
    coef = dict(zip(feats, m.coef_.tolist()))
    return dict(label=label, n_rows=len(S), n_backbones=int(S.backbone_id.nunique()), interactions=False, feats=feats,
                intercept=float(m.intercept_), coef=coef, surviving={k: v for k, v in coef.items() if abs(v) > 1e-10},
                scaler_mean=sc.mean_.tolist(), scaler_scale=sc.scale_.tolist(), alpha=float(m.alpha_),
                train_r2=float(m.score(sc.transform(X), y)), lobo_rmse=rm(err), lobo_baseline_rmse=rm(base), rows=S.variant.tolist())
def pair_feats(seq, e1, e2):
    (i, a, _, _), (j, b, _, _) = sorted([e1, e2]); bet = seq[i + 1:j]; f1, f2 = edit_feats(seq, i, a), edit_feats(seq, j, b)
    return {"sep": j - i, "inv_sep": 1.0 / max(j - i, 1), "aro_between": sum(x in AROM for x in bet) / max(len(bet), 1),
            "n_W": float((a == "W") + (b == "W")), "mean_loc_ncpr": (f1["loc_ncpr"] + f2["loc_ncpr"]) / 2,
            "frac_removed": 2.0 / max(sum(x in AROM for x in seq), 1)}
def pair_rows(eff, mode="kelvin"):
    """Non-additivity of each measured pair: delta(pair) - [delta(single i) + delta(single j)], same backbone and T."""
    col = {"kelvin": "delta_K", "stickiness": "delta_E"}.get(mode, "delta")
    if not len(eff): return pd.DataFrame()
    s = {(r.backbone_id, r.edits[0][0]): r[col] for _, r in eff.iterrows() if r.n_edits == 1 and np.isfinite(r[col])}
    rows = []
    for _, r in eff.iterrows():
        if r.n_edits != 2 or not np.isfinite(r[col]) or any(e[2] != 1 for e in r.edits): continue
        e1, e2 = r.edits; a, b = s.get((r.backbone_id, e1[0])), s.get((r.backbone_id, e2[0]))
        if a is None or b is None: continue
        f = pair_feats(r.wt_seq, e1, e2); f.update({k: r[k] for k in CTX_ALL})
        f.update(variant=r.variant, backbone_id=r.backbone_id, y=r[col] - (a + b), y_err=np.nan); rows.append(f)
    return pd.DataFrame(rows)
def predict_edit(m, f):
    x = np.array([f[k] for k in m["feats"]], float)
    return m["intercept"] + float(((x - np.array(m["scaler_mean"])) / np.array(m["scaler_scale"])) @ np.array([m["coef"][k] for k in m["feats"]]))
def predict_variants(m, eff, mode="kelvin", pm=None, max_sep=40):
    out = []
    for _, r in eff.iterrows():
        p = 0.0
        for i, res, sg, new in r.edits:
            f = edit_feats(r.wt_seq, i, res, new); f.update({k: r[k] for k in CTX_ALL})
            if any(np.isnan(f[k]) for k in m["feats"]): p = np.nan; break
            p += sg * predict_edit(m, f)
        q = p
        if pm is not None and np.isfinite(p):
            rem = [e for e in r.edits if e[2] == 1]
            for x in range(len(rem)):
                for y in range(x + 1, len(rem)):
                    if abs(rem[x][0] - rem[y][0]) > max_sep: continue
                    g = pair_feats(r.wt_seq, rem[x], rem[y]); g.update({k: r[k] for k in CTX_ALL})
                    if not any(np.isnan(g[k]) for k in pm["feats"]): q += predict_edit(pm, g)
        sv = r.slope if mode == "kelvin" else (r.slope_E if mode == "stickiness" else 1.0)
        conv = (lambda v: v * sv / r.rho_wt) if mode in ("kelvin", "stickiness") else (lambda v: v)
        out.append(dict(variant=r.variant, actual=_f(r.delta), predicted=_f(conv(p)), predicted_pairs=_f(conv(q)) if pm is not None else np.nan,
                        predicted_K=_f(p) if mode != "fraction" else np.nan, predicted_pairs_K=_f(q) if (pm is not None and mode != "fraction") else np.nan,
                        actual_K=_f(r.delta_E if mode == "stickiness" else r.delta_K), n_edits=int(r.n_edits)))
    return out
def nonadditivity(eff, col="delta_K"):
    if not len(eff): return []
    s = {(r.backbone_id, r.edits[0][0]): (r.delta, r.get(col, np.nan)) for _, r in eff.iterrows() if r.n_edits == 1 and np.isfinite(r.delta)}
    out = []
    for _, r in eff.iterrows():
        if r.n_edits != 2 or not np.isfinite(r.delta): continue
        a, b = [s.get((r.backbone_id, e[0])) for e in r.edits]
        if a is None or b is None: continue
        dk = _f(r.get(col, np.nan))
        out.append(dict(variant=r.variant, backbone_id=r.backbone_id, subs=r.subs, delta_pair=r.delta, sum_singles=a[0] + b[0],
                        nonadditivity=r.delta - (a[0] + b[0]), err=r.delta_err, sep=abs(r.edits[0][0] - r.edits[1][0]),
                        nonadditivity_K=dk - (_f(a[1]) + _f(b[1])), aro_between=pair_feats(r.wt_seq, *r.edits)["aro_between"]))
    return out
def _vec(wt_seq, mut_seq, c0):
    E = edits(wt_seq, mut_seq)
    if not E: return None
    fs = [edit_feats(wt_seq, i, res, new) for i, res, _, new in E]
    v = {k: float(np.mean([f[k] for f in fs])) for k in fs[0]}; v["n_edits"] = float(len(E))
    v["sep"] = float(abs(E[0][0] - E[1][0])) if len(E) == 2 else 0.0; v.update(c0); return v
def propose(cand, df, refs, taken, k, cap, exclude, allcand=None):
    """Greedy farthest-point over untested candidates of backbones whose T_ref is known. taken: {(sequence, T)} measured or queued."""
    if k <= 0: return cand.head(0)
    df = collapse(df)
    elig = {bb: T for bb, (kind, T) in refs.items() if kind == "ref" and bb != "tau5" and bb not in exclude}
    wts = {bb: df[(df.variant == bb) & (df.temperature.astype(float) == float(T))].iloc[0] for bb, T in elig.items()}
    rows, refv = [], []
    ac = cand if allcand is None else allcand; n2s = dict(zip(ac.name, ac.sequence))
    for _, r in cand[cand.backbone_id.isin(list(elig))].iterrows():
        T = elig[r.backbone_id]
        if (r.sequence, float(T)) in taken: continue
        if "_B_s" in r["name"]:
            b, ij = r["name"].split("_B_s")
            if not all((n2s.get(f"{b}_A_s{i}"), float(T)) in taken for i in ij.split("_")): continue
        v = _vec(wts[r.backbone_id].sequence, r.sequence, ctx(wts[r.backbone_id]))
        if v: rows.append((r, T, v))
    for bb, T in elig.items():
        sub = df[(df.backbone_id == bb) & (df.temperature.astype(float) == float(T)) & (df.variant != bb)]
        for s in list(sub.sequence) + [s for (s, t) in taken if t == float(T) and s in set(cand[cand.backbone_id == bb].sequence)]:
            v = _vec(wts[bb].sequence, s, ctx(wts[bb]))
            if v: refv.append(v)
    if not rows: return cand.head(0)
    P = pd.DataFrame([v for _, _, v in rows])[PROP_F].astype(float); R = pd.DataFrame(refv)[PROP_F].astype(float) if refv else P.iloc[:0]
    allX = pd.concat([P, R]); mu, sd = allX.mean(), allX.std().replace(0, 1).fillna(1)
    Pn = ((P - mu) / sd).fillna(0).to_numpy(); Rn = ((R - mu) / sd).fillna(0).to_numpy()
    dmin = np.min(np.linalg.norm(Pn[:, None] - Rn[None], axis=2), axis=1) if len(Rn) else np.full(len(Pn), 1e9)
    bids = np.array([r.backbone_id for r, _, _ in rows]); chosen, dist, cnt = [], [], {}
    qlo, qhi = np.quantile(Pn, 0.1, axis=0), np.quantile(Pn, 0.9, axis=0)
    interior = np.all((Pn >= qlo) & (Pn <= qhi), axis=1)
    rng = np.random.default_rng(len(rows))
    for t in range(min(k, len(rows))):
        if t % 2 == 1:                                     # every other pick: a random interior candidate, to balance the extremes
            cands = [i for i in np.where(interior)[0] if dmin[i] >= 0 and cnt.get(bids[i], 0) < cap]
            if cands:
                pick = int(rng.choice(cands)); chosen.append(pick); dist.append(float(dmin[pick])); cnt[bids[pick]] = cnt.get(bids[pick], 0) + 1
                dmin = np.minimum(dmin, np.linalg.norm(Pn - Pn[pick], axis=1)); dmin[chosen] = -1; continue
        pick = next((i for i in np.argsort(-dmin) if dmin[i] >= 0 and cnt.get(bids[i], 0) < cap), None)
        if pick is None: break
        chosen.append(pick); dist.append(float(dmin[pick])); cnt[bids[pick]] = cnt.get(bids[pick], 0) + 1
        dmin = np.minimum(dmin, np.linalg.norm(Pn - Pn[pick], axis=1)); dmin[chosen] = -1
    out = []
    for i, d in zip(chosen, dist):
        r, T, v = rows[i]
        h = (f"per-aromatic effect of {r.subs} (pos {v['frac_pos']:.2f}, {v['loc_aro']*14:.0f} aromatics within +/-7) in {r.backbone_id} @ {T} K"
             if r.campaign == "A_single" else f"non-additivity of {r.subs} vs its two singles in {r.backbone_id} @ {T} K")
        out.append(dict(name=r["name"], backbone_id=r.backbone_id, subs=r.subs, campaign=r.campaign, T=int(T), info_dist=d, hypothesis=h))
    return pd.DataFrame(out)
SOFT = set("GSNQ")
def spacer_sites(eff, c, n_per=2):
    """Sites for the spacer-context campaign: measured single removals whose +/-3 neighbourhood has the most soft (G/S/N/Q) spacers to turn into Ala."""
    out = {}
    for bb in c.get("spacer_backbones", ["FUS_LCD", "A1_LCD"]):
        sub = eff[(eff.backbone_id == bb) & (eff.n_edits == 1)] if len(eff) else eff
        cand = []
        for _, r in sub.iterrows():
            if not np.isfinite(_f(r.delta_E)): continue
            i = r.edits[0][0]; seq = r.wt_seq
            sp = [j for j in range(max(0, i - 3), min(len(seq), i + 4)) if j != i and seq[j] in SOFT]
            if len(sp) >= 3: cand.append((len(sp), i, r.edits[0][1], sp))
        out[bb] = sorted(cand, reverse=True)[:n_per]
    return out
def spacer_variants(eff, c):
    """Per site: N (spacers -> Ala), N+R (same, aromatic -> Ser), and N's own +eps run. Effect in context = eps_of_rho(N curve, rho_NR)."""
    V = []
    for bb, sites in spacer_sites(eff, c).items():
        for _, i, res, sp in sites:
            seq = eff[(eff.backbone_id == bb)].iloc[0].wt_seq
            subs = [f"{seq[j]}{j+1}A" for j in sp]
            V.append(dict(backbone_id=bb, name=f"{bb}_N_s{i}", subs=subs, kind="context", site=i, res=res))
            V.append(dict(backbone_id=bb, name=f"{bb}_NR_s{i}", subs=subs + [f"{res}{i+1}S"], kind="context_removal", site=i, res=res))
    return V
def region_variants(eff, mg, c):
    """Two aromatic regions per protein (3 aromatics within region_span, regions >= region_gap apart) plus both, sized so the
    predicted group effect stays under half of that protein's margin."""
    span, gap, frac = int(c.get("region_span", 25)), int(c.get("region_gap", 40)), float(c.get("region_margin_frac", 0.5))
    out = []
    for bb in [b for b in eff.backbone_id.unique() if b != "tau5"] if len(eff) else []:
        g = mg.get(bb, {})
        if g.get("status") != "ok": continue
        sub = eff[(eff.backbone_id == bb) & (eff.n_edits == 1)]
        mean_eff = float(np.nanmean([abs(_f(r.delta_E)) for _, r in sub.iterrows()]) or np.nan)
        if not np.isfinite(mean_eff) or mean_eff <= 0: continue
        n_fit = int(frac * g["margin"] / mean_eff)
        if n_fit < 2: continue                              # even two removals would exceed the allowed share of this protein's margin
        n_max = min(3, n_fit)
        seq = sub.iloc[0].wt_seq; ar = [j for j, a in enumerate(seq) if a in AROM]
        groups = [ar[k:k + n_max] for k in range(len(ar) - n_max + 1) if ar[k + n_max - 1] - ar[k] <= span]
        if len(groups) < 2: continue
        A = groups[0]; B = next((x for x in groups if x[0] - A[-1] >= gap), None)
        if B is None: continue
        mk = lambda ix: [f"{seq[j]}{j+1}S" for j in ix]
        tag = lambda ix: "_".join(str(j) for j in ix)
        out += [dict(backbone_id=bb, name=f"{bb}_R_a{tag(A)}", subs=mk(A), kind="region", group="A", idx=A, n_aro=n_max, margin=g["margin"]),
                dict(backbone_id=bb, name=f"{bb}_R_b{tag(B)}", subs=mk(B), kind="region", group="B", idx=B, n_aro=n_max, margin=g["margin"]),
                dict(backbone_id=bb, name=f"{bb}_R_ab{tag(A)}_{tag(B)}", subs=mk(A) + mk(B), kind="region", group="AB", idx=A + B, n_aro=2 * n_max, margin=g["margin"])]
    return out
def repeat_targets(eff, c, n=2):
    """Variants worth a second run: the largest measured effect (most likely to be outside the linear range) and the noisiest one."""
    if not len(eff): return []
    S = eff[(eff.n_edits == 1) & eff.delta_E.apply(lambda x: np.isfinite(_f(x)))]
    if not len(S): return []
    big = S.reindex(S.delta_E.abs().sort_values(ascending=False).index).variant.tolist()
    noisy = S.reindex(S.delta_E_err.abs().sort_values(ascending=False).index).variant.tolist()
    out = []
    for v in [x for pair in zip(big, noisy) for x in pair]:
        if v not in out: out.append(v)
        if len(out) >= n: break
    return out
def context_effects(df, refs, c, eff):
    """Spacer-context campaign read-out: removal effect measured inside the Ala-rich context, next to the same removal in the WT context."""
    d = collapse(df); out = []
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        sub = d[(d.temperature.astype(float) == float(T)) & (d.backbone_id == bb)]
        for _, nr in sub[sub.variant.astype(str).str.contains("_NR_s")].iterrows():
            i = int(str(nr.variant).rsplit("_s", 1)[1]); base = f"{bb}_N_s{i}"
            N = sub[sub.variant == base]; E = sub[sub.variant == base + "_eps102"]
            if N.empty: continue
            pts = [(1.0, _f(N.iloc[0].rho_dense_core), _f(N.iloc[0].rho_dense_core_err))]
            if not E.empty and str(E.iloc[0].status) == "done":
                pts.append((float(c.get("eps_scale", 1.02)), _f(E.iloc[0].rho_dense_core), _f(E.iloc[0].rho_dense_core_err)))
            cv = eps_curve_for(pts); u, g = eps_of_rho(cv, _f(nr.rho_dense_core)) if cv else (np.nan, np.nan)
            w = eff[(eff.backbone_id == bb) & (eff.n_edits == 1)] if len(eff) else eff
            wt_u = next((_f(r.delta_E) for _, r in w.iterrows() if r.edits[0][0] == i), np.nan)
            lam = lam_for(bb, T, N.iloc[0].sequence) or {}
            nb = [a for j, a in enumerate(N.iloc[0].sequence[max(0, i - 7):i + 8]) if max(0, i - 7) + j != i]
            out.append(dict(backbone_id=bb, site=i, variant=nr.variant, status=nr.status, in_context=u, in_wt=wt_u,
                            loc_lam=float(np.mean([lam.get(a, np.nan) for a in nb])) if lam else np.nan,
                            have_eps=not E.empty and str(E.iloc[0].status) == "done"))
    return out
def region_effects(df, refs, c, eff, se):
    """Region campaign read-out: each region's effect vs the sum of its singles, and A+B vs A + B (all in contact-strength units)."""
    d = collapse(df); out = []
    for bb, (kind, T) in refs.items():
        if kind != "ref": continue
        cv = se.get(bb, {}).get("curve") if se.get(bb, {}).get("status") == "ok" else None
        sub = d[(d.temperature.astype(float) == float(T)) & (d.backbone_id == bb) & d.variant.astype(str).str.contains("_R_")]
        if sub.empty: continue
        sing = {r.edits[0][0]: _f(r.delta_E) for _, r in eff[(eff.backbone_id == bb) & (eff.n_edits == 1)].iterrows()} if len(eff) else {}
        got = {}
        for _, r in sub.iterrows():
            nm = str(r.variant); tag = nm.split("_R_")[1]; grp = "AB" if tag.startswith("ab") else tag[0].upper()
            ix = [int(x) for x in tag.lstrip("ab").strip("_").replace("__", "_").split("_") if x.isdigit()]
            u, _g = eps_of_rho(cv, _f(r.rho_dense_core)) if (cv and str(r.status) == "done") else (np.nan, np.nan)
            got[grp] = dict(variant=nm, idx=ix, u=u, status=r.status, dissolved=str(r.status) != "done")
            s = sum(sing.get(j, np.nan) for j in ix)
            out.append(dict(backbone_id=bb, group=grp, variant=nm, n_aro=len(ix), measured=u, sum_singles=s,
                            nonadd=(u - s) if np.isfinite(u) and np.isfinite(s) else np.nan, dissolved=str(r.status) != "done"))
        if {"A", "B", "AB"} <= set(got) and all(np.isfinite(got[k]["u"]) for k in ("A", "B", "AB")):
            out.append(dict(backbone_id=bb, group="AB vs A+B", variant=got["AB"]["variant"], n_aro=len(got["AB"]["idx"]),
                            measured=got["AB"]["u"], sum_singles=got["A"]["u"] + got["B"]["u"],
                            nonadd=got["AB"]["u"] - got["A"]["u"] - got["B"]["u"], dissolved=False))
    return out
def selftest(df, c):
    refs = ref_temps(df, c, c["backbones"] + ["tau5"]); sl = slopes(df, refs, c); se = eps_slopes(df, refs, c); mode = c.get("target_mode", "kelvin")
    eff = effect_table(df, refs, "train", sl, se); S = single_rows(eff, mode)
    if len(S) < 3: S = single_rows(eff, "fraction"); mode = "fraction"; print("SELFTEST: slopes not measured yet -> testing the pipeline in fraction mode")
    if len(S) < 3: print("SELFTEST skipped: fewer than 3 real single edits"); return
    rng = np.random.default_rng(0); need = len(FEATS) + 6; parts = [S]
    while sum(len(x) for x in parts) < need:
        J = S.copy(); J["y"] = J.y * (1 + 0.1 * rng.standard_normal(len(J))); J["end_dist"] = J.end_dist * (1 + 0.05 * rng.standard_normal(len(J))); parts.append(J)
    notes = []; m = fit(pd.concat(parts, ignore_index=True), notes)
    assert m is not None, notes
    te = effect_table(df, {"tau5": refs.get("tau5", ("none", None))}, "test", sl, se); pr = predict_variants(m, te, mode)
    assert pr and (mode != "fraction" or all(np.isfinite(x["predicted"]) for x in pr)), pr
    P = pd.DataFrame([dict(inv_sep=1 / (3 + k), aro_between=0.05 * (k % 4), n_W=float(k % 3), mean_loc_ncpr=0.01 * k, ctx_aro_frac=0.1 + 0.01 * (k % 5),
                           ctx_omega_aro=0.5 + 0.05 * (k % 4), y=-0.02 * k * rng.random(), backbone_id=["a", "b", "c"][k % 3], variant=f"p{k}") for k in range(12)])
    pm = fit(P, notes, PAIR_F, "pair"); assert pm is not None, notes
    pr2 = predict_variants(m, te, mode, pm); assert len(pr2) == len(pr)
    print(f"SELFTEST OK: pair model fits ({pm['n_rows']} synthetic pairs) and adds pairwise terms to TAU5* predictions")
    print(f"SELFTEST OK: features {m['feats']}")
    print(f"SELFTEST OK: fitted on {m['n_rows']} (padded) rows; TAU5* predictions finite for {len(pr)} variants; d_omega_aro range "
          f"{S.d_omega_aro.min():+.3f}..{S.d_omega_aro.max():+.3f}")
if __name__ == "__main__":
    import json, sys
    c = json.load(open("config.json")); df = pd.read_csv("log.csv")
    refs = ref_temps(df, c, c["backbones"] + ["tau5"]); print("reference temperatures:", refs); sl = slopes(df, refs, c); print("temperature slopes:", sl)
    se = eps_slopes(df, refs, c); print("stickiness slopes:", se); eff = effect_table(df, refs, "train", sl, se); notes = []
    if len(eff): print(eff[["variant", "backbone_id", "T", "subs", "n_edits", "delta", "delta_err", "delta_K", "status"]].round(4).to_string(index=False))
    m = fit(single_rows(eff, c.get("target_mode", "kelvin")), notes); print("model:", "not yet" if m is None else {k: m[k] for k in ["n_rows", "n_backbones", "train_r2", "lobo_rmse", "lobo_baseline_rmse", "surviving"]})
    P = pair_rows(eff, c.get("target_mode", "kelvin")); pm = fit(P, notes, PAIR_F, "pair") if len(P) else None
    print("pair model:", "not yet" if pm is None else {k: pm[k] for k in ["n_rows", "train_r2", "surviving"]}, "| measured pairs with both singles:", len(P))
    print("\n".join(notes))
    if "--selftest" in sys.argv: selftest(df, c)
