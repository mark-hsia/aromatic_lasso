#!/usr/bin/env python3
"""Density profiles and coexistence densities for the HPS-T runs.

Same physics as the HPS-Urry analysis: per-frame chain unwrapping, mass
-weighted circular-mean slab recentring, mass histogram along z, dense and
dilute densities by block averaging over the production half. The only
differences from that script are the directory layout (run/slab/<variant>/T<T>)
and reading the sequence from build_meta.json's per-variant block.

Bead masses are per amino acid (openabc HPSParser table), not per element:
the CA PDB declares element C, so element mass would undercount by ~8.4x.

  python scripts/23_density.py --variant WT --temperature 350
  python scripts/23_density.py --all
"""
import argparse
import glob
import json
import os
import re
import sys
import warnings

import mdtraj as md
import numpy as np

import os as _os
SALT_TAG = _os.environ.get('HPST_SALT_TAG', '')
Z_MULT = float(_os.environ.get('HPST_Z_MULT', '5.0'))
RUN_TAG = (SALT_TAG + '_' if SALT_TAG else '') + f'z{int(round(Z_MULT))}'
META = 'inputs/build_meta' + (('_'+SALT_TAG) if SALT_TAG else '') + '.json'
SEED = 'inputs/seed_state.xml'
# removed hard-coded 'Z_MULT = 5.0' (folded Z20 slabs into 50.6 nm)
BIN_NM = 0.5
EQUIL_FRAC = 0.5
N_BLOCKS = 5
CHUNK = 500
AMU_PER_NM3_TO_MG_ML = 1.66053906660

HPS_MASS = {'ALA': 71.08, 'ARG': 156.2, 'ASN': 114.1, 'ASP': 115.1,
            'CYS': 103.1, 'GLN': 128.1, 'GLU': 129.1, 'GLY': 57.05,
            'HIS': 137.1, 'ILE': 113.2, 'LEU': 113.2, 'LYS': 128.2,
            'MET': 131.2, 'PHE': 147.2, 'PRO': 97.12, 'SER': 87.08,
            'THR': 101.1, 'TRP': 186.2, 'TYR': 163.2, 'VAL': 99.07}


def slab_box(variant=None):
    import openmm as mm
    import openmm.unit as unit
    _p = f'inputs_{variant}/seed_state.xml'
    _p = _p if (variant and os.path.exists(_p)) else SEED
    print(f'box seed   : {_p}')
    with open(_p) as f:
        st = mm.XmlSerializer.deserialize(f.read())
    bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    box = np.array([float(bv[i, i]) for i in range(3)])
    box[2] *= Z_MULT
    return box


def unwrap_chains(xyz, box, n_mol, n_res):
    nf = xyz.shape[0]
    c = xyz.reshape(nf, n_mol, n_res, 3).copy()
    L = box[:, None, None, :]
    d = np.diff(c, axis=2)
    d -= L * np.round(d / L)
    c[:, :, 1:, :] = c[:, :, :1, :] + np.cumsum(d, axis=2)
    return c


def slab_centre_z(com_z, mass_per_mol, Lz):
    theta = 2.0 * np.pi * com_z / Lz[:, None]
    w = mass_per_mol[None, :]
    return (np.arctan2((w * np.sin(theta)).sum(1),
                       (w * np.cos(theta)).sum(1)) % (2 * np.pi)) * Lz / (2 * np.pi)


def process(variant, temperature, out_root='results', replicate=0):
    with open(META) as f:
        meta = json.load(f)
    n_mol = int(meta['n_mol'])
    n_res = int(meta['n_residues'])
    vspec = meta['variants'][variant]
    top_pdb = vspec['top']

    tag = f'T{int(round(temperature))}'
    rep_sfx = '' if replicate == 0 else f'_r{replicate:02d}'
    dcd = f'run/slab_{RUN_TAG}/{variant}/{tag}{rep_sfx}/traj.dcd'
    if not os.path.exists(dcd):
        warnings.warn(f'missing {dcd}')
        return None

    top = md.load_topology(top_pdb)
    resnames = [a.residue.name for a in top.atoms]
    missing = sorted(set(resnames) - set(HPS_MASS))
    if missing:
        raise SystemExit(f'no HPS mass for {missing}')
    mass = np.array([HPS_MASS[r] for r in resnames], dtype=float)
    n_res = mass.shape[0] // n_mol  # per-variant (META n_residues is Tau5's 119)
    if mass.shape[0] != n_mol * n_res:
        raise SystemExit(f'{top_pdb}: {mass.shape[0]} atoms, '
                         f'expected {n_mol * n_res}')
    mass_mol = mass.reshape(n_mol, n_res)
    mass_per_mol = mass_mol.sum(1)
    total_mass = mass.sum()

    box = slab_box(variant)
    _sf = f'run/slab_{RUN_TAG}/{variant}/{tag}{rep_sfx}/state_final.xml'
    if os.path.exists(_sf):
        import openmm as _mm, openmm.unit as _u
        _bv = _mm.XmlSerializer.deserialize(open(_sf).read()).getPeriodicBoxVectors(asNumpy=True).value_in_unit(_u.nanometer)
        _bf = np.array([float(_bv[i, i]) for i in range(3)])
        if np.abs(_bf / box - 1).max() > 0.01: raise SystemExit(f'box mismatch: seed-derived {box} vs state_final {_bf}')
        print(f'box check  : state_final {np.round(_bf, 3)} OK')
    print(f'\n=== {variant} {temperature} K ===')
    print(f'trajectory : {dcd}')
    print(f'chain mass : {mass_per_mol[0]:.1f} amu   system {total_mass:.0f} amu')
    print(f'slab box   : {np.round(box, 3)} nm')

    profiles = []
    nbins = int(round(box[2] / BIN_NM))
    for chunk in md.iterload(dcd, top=top, chunk=CHUNK):
        xyz = chunk.xyz.astype(np.float64)
        b = np.tile(box, (xyz.shape[0], 1))
        c = unwrap_chains(xyz, b, n_mol, n_res)
        com = (c * mass_mol[None, :, :, None]).sum(2) / mass_per_mol[None, :, None]
        centre = slab_centre_z(com[:, :, 2], mass_per_mol, b[:, 2])
        z = c[:, :, :, 2].reshape(xyz.shape[0], -1)
        z = (z - centre[:, None] + box[2] / 2.0) % box[2]
        vbin = box[0] * box[1] * (box[2] / nbins)
        for i in range(xyz.shape[0]):
            h, _ = np.histogram(z[i], bins=nbins, range=(0.0, box[2]), weights=mass)
            profiles.append(h / vbin * AMU_PER_NM3_TO_MG_ML)
        print(f'  {len(profiles)} frames', end='\r', flush=True)

    prof = np.asarray(profiles)
    nf, nb = prof.shape
    Lz = box[2]
    zc = 0.5 * (np.linspace(0, Lz, nb + 1)[:-1] + np.linspace(0, Lz, nb + 1)[1:])
    print(f'  {nf} frames, {nb} bins, Lz {Lz:.2f} nm            ')

    recovered = (prof.mean(0) / AMU_PER_NM3_TO_MG_ML
                 * box[0] * box[1] * (Lz / nb)).sum()
    print(f'  mass check : {recovered:.0f} vs {total_mass:.0f} amu '
          f'({100 * recovered / total_mass:.2f}%)')

    prod = prof[int(nf * EQUIL_FRAC):]
    dz = np.abs(zc - Lz / 2.0)
    # absolute-nm bands: dense = central slab core, dilute = far vapor region.
    # Fractions of Lz break at large Z (outer 40% of 152 nm is all vacuum,
    # and 10% of 152 nm would spill past the ~18 nm slab).
    DENSE_HALF_NM = 8.0    # slab core half-width
    DILUTE_MIN_NM = 30.0   # start of the vapor region, from slab centre
    dense_t = prod[:, dz < DENSE_HALF_NM].mean(1)
    dilute_t = prod[:, dz > DILUTE_MIN_NM].mean(1)

    def blocked(x):
        m = np.array([b.mean() for b in np.array_split(x, N_BLOCKS)])
        mean = float(m.mean())
        err = float(m.std(ddof=1) / np.sqrt(N_BLOCKS)) if len(m) > 1 else 0.0
        if not np.isfinite(err):
            err = 0.0
        return mean, err

    dense, dense_e = blocked(dense_t)
    dilute, dilute_e = blocked(dilute_t)
    h = len(dilute_t) // 2
    drift = float(dilute_t[h:].mean() - dilute_t[:h].mean())

    print(f'  rho_dense  : {dense:8.2f} +/- {dense_e:.2f} mg/mL')
    print(f'  rho_dilute : {dilute:8.3f} +/- {dilute_e:.3f} mg/mL  (c_sat)')
    print(f'  dilute drift over production : {drift:+.3f} mg/mL')
    if dense > 0 and dilute / dense > 0.25:
        print('  NOTE: dilute/dense > 0.25 -- phases poorly separated; '
              'may be at or beyond a critical point')

    sysname = f'Tau5_hpst_{RUN_TAG}_{variant}_rep_T{int(round(temperature))}{rep_sfx}_Z{int(round(Lz))}'
    outdir = os.path.join(out_root, sysname)
    datadir = os.path.join(outdir, 'data')
    os.makedirs(datadir, exist_ok=True)
    np.save(os.path.join(datadir, f'{sysname}_profile.npy'), prof)
    np.save(os.path.join(datadir, f'{sysname}_dilute_array.npy'), dilute_t)
    np.savetxt(os.path.join(outdir, 'profile.csv'),
               np.column_stack([zc, prod.mean(0), prod.std(0)]),
               delimiter=',', header='z_nm,rho_mg_per_mL,sd_mg_per_mL', comments='')

    summary = dict(model='HPS-T', variant=variant,
                   substitutions=vspec.get('subs', []),
                   sequence=vspec.get('sequence'),
                   temperature_K=float(temperature),
                   n_frames=int(nf), n_frames_production=int(len(prod)),
                   box_x_nm=float(box[0]), box_y_nm=float(box[1]), box_z_nm=float(Lz),
                   bin_nm=BIN_NM, chain_mass_amu=float(mass_per_mol[0]),
                   system_mass_amu=float(total_mass),
                   rho_dense_mg_per_mL=dense, rho_dense_err=dense_e,
                   rho_dilute_mg_per_mL=dilute, rho_dilute_err=dilute_e,
                   csat_mg_per_mL=dilute, dilute_drift_mg_per_mL=drift,
                   mass_recovery_pct=float(100 * recovered / total_mass))
    with open(os.path.join(outdir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'  wrote {outdir}/')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant')
    ap.add_argument('--temperature', type=float)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--replicate', type=int, default=0)
    a = ap.parse_args()

    with open(META) as f:
        variants = list(json.load(f)['variants'])

    rows = []
    if a.all:
        for V in variants:
            temps = sorted(int(re.search(r'T(\d+)', os.path.basename(d)).group(1))
                           for d in glob.glob(f'run/slab/{V}/T*')
                           if os.path.exists(f'{d}/traj.dcd'))
            for T in temps:
                s = process(V, float(T))
                if s:
                    rows.append(s)
    elif a.variant and a.temperature is not None:
        s = process(a.variant, a.temperature, replicate=a.replicate)
        if s:
            rows.append(s)
    else:
        raise SystemExit('pass --all, or --variant V --temperature T')

    if len(rows) > 1:
        print('\n=== HPS-T coexistence summary ===')
        print(f'{"variant":>14} {"T(K)":>6} {"rho_dense":>11} {"c_sat":>10} {"ratio":>7}')
        for s in sorted(rows, key=lambda r: (r['variant'], r['temperature_K'])):
            rr = (s['rho_dilute_mg_per_mL'] / s['rho_dense_mg_per_mL']
                  if s['rho_dense_mg_per_mL'] else float('nan'))
            print(f'{s["variant"]:>14} {s["temperature_K"]:6.0f} '
                  f'{s["rho_dense_mg_per_mL"]:11.2f} '
                  f'{s["rho_dilute_mg_per_mL"]:10.3f} {rr:7.3f}')
        with open('results/coexistence_hpst' + (('_'+RUN_TAG) if RUN_TAG!='z5' else '') + '.json', 'w') as f:
            json.dump(sorted(rows, key=lambda r: (r['variant'], r['temperature_K'])),
                      f, indent=2)
        print('\nwrote results/coexistence_hpst.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
