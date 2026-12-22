#!/usr/bin/env python3
"""Adaptive dense/dilute bands from each slab's own tanh profile. Usage: 25_profile_fit.py <results_dir> ..."""
import glob, json, os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
EQ, NB = 0.5, 5
def model(z, rd, rv, z0, w): return rv + 0.5 * (rd - rv) * (1 - np.tanh((np.abs(z) - z0) / w))
def blocked(x):
    m = np.array([b.mean() for b in np.array_split(x, NB)]); return float(m.mean()), float(m.std(ddof=1) / np.sqrt(NB))
os.makedirs("figures", exist_ok=True)
for d in sys.argv[1:]:
    s = json.load(open(f"{d}/summary.json")); p = np.load(glob.glob(f"{d}/data/*profile.npy")[0]); nf, nb = p.shape
    Lz = s["box_z_nm"]; zc = (np.arange(nb) + 0.5) * Lz / nb - Lz / 2; prod = p[int(nf * EQ):]; m = np.nanmean(prod, 0)
    rd0 = np.percentile(m, 99); rv0 = np.median(m[np.abs(zc) > Lz / 4]); ab = np.abs(zc)[m > (rd0 + rv0) / 2]
    try:
        (rd, rv, z0, w), _ = curve_fit(model, zc, m, p0=[rd0, rv0, ab.max() if ab.size else 5, 1.0], bounds=([0, 0, 0.5, 0.05], [5000, 2000, Lz / 2, 30]))
    except Exception as e: print(f"{d}: FIT FAILED {e}"); continue
    ch = max(z0 - 2 * w, 0.75); vs = z0 + 4 * w; core = np.abs(zc) < ch; vap = np.abs(zc) > vs
    dn, dne = blocked(prod[:, core].mean(1)); dl, dle = blocked(prod[:, vap].mean(1)) if vap.any() else (np.nan, np.nan)
    bx, by = s["box_x_nm"], s["box_y_nm"]; vl = Lz - 2 * vs
    fl = (np.nansum(p[0]) * bx * by * (Lz / nb) * 1e-21 / 50) / (bx * by * vl * 1e-21) if vl > 0 else np.nan
    slab_ok = (w < 29.9) and (vl > 0)
    print(f"{os.path.basename(d)}\n  tanh: rho_d {rd:7.1f}  rho_v {rv:7.3f}  z0 {z0:5.2f} nm  w {w:5.2f} nm  | core |z|<{ch:.2f}  vapor |z|>{vs:.1f}")
    print(f"  CORE rho_dense {dn:7.1f} +/- {dne:5.1f}   VAPOR c_sat {dl:7.3f} +/- {dle:6.3f}  floor {fl:.2f} {'' if dl > fl else '(<floor)'}   dil/dense {dl/dn:.3f}  {'SLAB' if slab_ok else 'NO SLAB (fit at bound)'}")
    print("  profile |z|: " + "  ".join(f"{z:.0f}:{np.interp(z, np.abs(zc[zc>=0]), m[zc>=0]):.0f}" for z in [0, 2, 4, 6, 8, 10, 12, 15, 20, 30, 60]))
    s.update(rho_dense_core=dn, rho_dense_core_err=dne, csat_vapor=dl, csat_vapor_err=dle, tanh_rho_dense=rd, tanh_rho_dilute=rv,
             tanh_z0_nm=z0, tanh_w_nm=w, core_halfwidth_nm=ch, vapor_start_nm=vs, band_method="tanh_adaptive_v1", csat_floor_mg_per_mL=fl, csat_resolved=bool(dl > fl), slab_ok=bool(slab_ok))
    json.dump(s, open(f"{d}/summary.json", "w"), indent=2)
    plt.figure(figsize=(6, 3)); plt.plot(zc, m, lw=1); plt.plot(zc, model(zc, rd, rv, z0, w), "--", lw=1)
    plt.axvspan(-ch, ch, alpha=.15, color="g"); plt.axvline(vs, c="r", lw=.5); plt.axvline(-vs, c="r", lw=.5); plt.yscale("symlog", linthresh=1)
    plt.title(os.path.basename(d), fontsize=7); plt.xlabel("z (nm)"); plt.ylabel("mg/mL"); plt.tight_layout(); plt.savefig(f"figures/profile_{os.path.basename(d)}.png", dpi=120); plt.close()
