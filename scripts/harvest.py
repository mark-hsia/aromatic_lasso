import os, glob, json, numpy as np, pandas as pd
from aa_common import p, sh, cfg, log
from features import features
def rdirs(V, T, rep=None):
    c = cfg(); sfx = "*" if rep is None else ("" if int(rep) == 0 else f"_r{int(rep):02d}")
    return sorted(d for d in glob.glob(p("results", f"Tau5_hpst_{c['salt_tag']}_z{c['z_mult']}_{V}_rep_T{int(T)}{sfx}_Z*")) if not d.endswith("_Z51"))
def analyze(V, T, rep=0):
    c = cfg(); env = {"HPST_SALT_TAG": c["salt_tag"], "HPST_Z_MULT": str(c["z_mult"])}
    r = sh(f"python scripts/23_density.py --variant {V} --temperature {T} --replicate {rep}", env=env)
    if r.returncode: log(f"23 FAILED {V} T{T} r{rep}: {r.stderr[-400:]}"); return None
    ds = rdirs(V, T, rep)
    if not ds: log(f"no results dir for {V} T{T} r{rep}"); return None
    r = sh(f"python scripts/25_profile_fit.py {ds[0]}")
    if r.returncode: log(f"25 FAILED {ds[0]}: {r.stderr[-400:]}"); return None
    return json.load(open(os.path.join(ds[0], "summary.json")))
def variant_info(V, meta):
    c = cfg(); e = meta["variants"][V]; seq = e["sequence"]
    bb = "tau5" if V in c["test_variants"] else (e.get("backbone") or (V[:-4] if V.endswith("_cen") else V))
    subs = [str(s) for s in (e.get("subs") or [])]; L = len(meta["variants"][bb]["sequence"]) if bb in meta["variants"] else len(seq)
    try: fp = float(np.mean([int(s[1:-1]) - 1 for s in subs]) / L) if subs else np.nan
    except ValueError: fp = np.nan
    return seq, "/".join(subs), bb, fp
def label_row(V, T, s, meta, campaign=""):
    c = cfg(); seq, subs, bb, fp = variant_info(V, meta)
    row = dict(variant=V, backbone_id=bb, sequence=seq, subs=subs, campaign=campaign, frac_pos=fp, temperature=int(T),
               split="test" if bb == "tau5" else "train", property_source="slab", channel=c["target_col"],
               rho_dense_core=s.get("rho_dense_core"), rho_dense_core_err=s.get("rho_dense_core_err"), csat_vapor=s.get("csat_vapor"),
               csat_floor=s.get("csat_floor_mg_per_mL"), slab_ok=bool(s.get("slab_ok")), tanh_z0_nm=s.get("tanh_z0_nm"), tanh_w_nm=s.get("tanh_w_nm"))
    row["status"] = "done" if row["slab_ok"] else "no_slab"
    row["property"] = row[c["target_col"]] if row["slab_ok"] else np.nan
    row.update(features(seq)); return row
def upsert(df, row):
    for k in row:
        if k not in df.columns: df[k] = np.nan
    row.setdefault("rep", 0)
    if "rep" not in df.columns: df["rep"] = 0
    df["rep"] = df["rep"].fillna(0).astype(int)
    m = (df.variant == row["variant"]) & (df.temperature.astype(float) == float(row["temperature"])) & (df.rep == int(row["rep"]))
    if m.any():
        for k, v in row.items(): df.loc[m, k] = v
        return df
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)
def refresh_test_rows(df, meta):
    c = cfg()
    if "property_folded" not in df.columns: df["property_folded"] = np.where(df.split == "test", df.property, np.nan)
    for V in c["test_variants"]:
        for T in (c["target_T"], c["secondary_T"]):
            ss = [json.load(open(os.path.join(d, "summary.json"))) for d in rdirs(V, T) if os.path.exists(os.path.join(d, "summary.json"))]
            ss = [s for s in ss if "rho_dense_core" in s]
            if not ss: continue
            agg = {k: float(np.nanmean([s.get(k, np.nan) for s in ss])) for k in ["rho_dense_core", "csat_vapor", "csat_floor_mg_per_mL", "tanh_z0_nm", "tanh_w_nm"]}
            agg["rho_dense_core_err"] = float(np.std([s["rho_dense_core"] for s in ss], ddof=1) / np.sqrt(len(ss))) if len(ss) > 1 else ss[0].get("rho_dense_core_err")
            agg["slab_ok"] = all(s.get("slab_ok") for s in ss)
            row = label_row(V, T, agg, meta); row["n_replicates"] = len(ss); df = upsert(df, row)
    return df
