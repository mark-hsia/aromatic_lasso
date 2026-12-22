import glob, json, os, collections, numpy as np
SRC = os.environ["SRC"]; VS = ["WT","R2aroS","R3aroS","R2R3aroS","allAroSH","C404Y","h2SA","h3A"]
def ms(x):
    x = np.array(x, float); return (x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)
new, old = collections.defaultdict(list), collections.defaultdict(list)
for f in glob.glob("results/Tau5_hpst_hs500_z20_*_rep_T*_Z2*/summary.json"):
    s = json.load(open(f))
    if s.get("band_method") != "tanh_adaptive_v1" or s["variant"] not in VS: continue
    new[(s["variant"], int(round(s["temperature_K"])))].append((s["rho_dense_core"], s["csat_vapor"], s["csat_floor_mg_per_mL"], s["slab_ok"]))
for f in glob.glob(f"{SRC}/results/Tau5_hpst_hs500_z20_*_rep_T*_Z51/summary.json"):
    s = json.load(open(f))
    if s["variant"] in VS: old[(s["variant"], int(round(s["temperature_K"])))].append((s["rho_dense_mg_per_mL"], s["csat_mg_per_mL"]))
out = {}
for T in (360, 280):
    print(f"\n===== T {T} K   (new = tanh-adaptive bands, correct Lz; old = folded 50.6 nm)")
    print(f"{'variant':9} {'n':>2} {'old_rho':>8} {'new_rho':>8} {'+/-':>5} {'dRho_vsWT':>9} | {'old_csat':>8} {'new_csat':>8} {'+/-':>6} {'floor':>5} {'dCsat_vsWT':>10} slab")
    wt = new.get(("WT", T))
    for v in VS:
        r = new.get((v, T)); o = old.get((v, T))
        if not r: print(f"{v:9} missing"); continue
        rho, rhoe = ms([a[0] for a in r]); cs, cse = ms([a[1] for a in r]); fl = np.mean([a[2] for a in r]); ok = all(a[3] for a in r)
        orho = np.mean([a[0] for a in o]) if o else np.nan; ocs = np.mean([a[1] for a in o]) if o else np.nan
        dr = rho - ms([a[0] for a in wt])[0] if wt else np.nan; dc = cs - ms([a[1] for a in wt])[0] if wt else np.nan
        out[f"{v}_T{T}"] = dict(rho_dense=rho, rho_err=rhoe, csat=cs, csat_err=cse, floor=fl, n=len(r))
        print(f"{v:9} {len(r):>2} {orho:8.1f} {rho:8.1f} {rhoe:5.1f} {dr:+9.1f} | {ocs:8.3f} {cs:8.3f} {cse:6.3f} {fl:5.2f} {dc:+10.3f} {'ok' if ok else 'NO'}{'' if cs > fl else '  <floor'}")
json.dump(out, open("results/tau5_heldout_corrected.json", "w"), indent=2); print("\nwrote results/tau5_heldout_corrected.json")
