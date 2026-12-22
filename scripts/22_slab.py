#!/usr/bin/env python3
"""HPS-T slab production run: one variant, one temperature, pure NVT.

Loads the temperature-specific system built by 21_build_systems.py, seeds from
the compressed configuration, elongates z, and runs NVT. No barostat: the
condensate coexists with vacuum, so its equilibrium pressure is ~0 and a
barostat compresses without bound.

The seed is the HPS-Urry 150 K compressed state, used for positions only.
HPS-T cannot perform that compression itself (lambda_H ~ -8 at 150 K), and
using one seed for all six runs gives them an identical starting geometry.

Chains are made whole across periodic images before centring; mean-centring raw
unwrapped coordinates scatters molecules across images instead of producing a
compact slab.

  python 22_slab.py --variant WT --temperature 350 --steps 1000000000
"""
import argparse
import json
import os
import sys
import time as walltime

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

def seed_state_path(variant):
    # backbones + their _cen mutants keep their own compressed seed; the
    # original Tau5 variants share inputs/seed_state.xml
    cand = f'inputs_{variant}/seed_state.xml'
    return cand if os.path.exists(cand) else 'inputs/seed_state.xml'

Z_MULT = float(os.environ.get('HPST_Z_MULT', '5.0'))
SALT_TAG = os.environ.get('HPST_SALT_TAG', '')   # '' = 100 mM default systems
META = 'inputs/build_meta' + (('_' + SALT_TAG) if SALT_TAG else '') + '.json'
DT_FS = 10.0
FRICTION = 0.5          # 1/ps
CHUNK = 100_000
REPORT = 100_000
DCD_EVERY = 100_000     # 1 ns per frame
SAVE_EVERY = 1_000_000  # checkpoint every 10 ns
DH_CUTOFF_NM = 3.5


def system_path(meta, variant, T):
    # salt-tagged builds live under run/systems_<tag>/<variant>/system_T<T>.xml
    _ = SALT_TAG  # documented dependency
    entry = meta['variants'][variant]['systems']
    for key in (str(T), str(float(T)), str(int(round(T)))):
        if key in entry:
            return entry[key]['path']
    raise SystemExit(f'no system for {variant} at {T} K; have '
                     f'{sorted(entry)}')


def make_whole_and_center(pos, box_l, n_mol, n_res, new_c):
    pos = np.asarray(pos, dtype=float)
    out = np.empty_like(pos)
    for m in range(n_mol):
        s = slice(m * n_res, (m + 1) * n_res)
        c = pos[s].copy()
        for i in range(1, len(c)):
            d = c[i] - c[i - 1]
            c[i] = c[i - 1] + (d + box_l / 2.0) % box_l - box_l / 2.0
        out[s] = c - np.floor(c.mean(0) / box_l) * box_l
    target = np.array([box_l[0] / 2.0, box_l[1] / 2.0, new_c / 2.0])
    out = out + (target - out.mean(0))
    # Wrap each WHOLE chain (by its COM) into the slab box so no chain sits
    # outside [0,L]: xy use the compressed box, z the expanded box. Tau5's
    # 119-mer in a 10 nm cube rarely left the box so this was unnecessary;
    # longer backbones (DDX4 236-mer, 13 nm) swing far outside -> overlapping
    # periodic images -> NaN at minimization. Wrapping by COM keeps chains
    # intact (never split across the boundary).
    full_box = np.array([box_l[0], box_l[1], new_c])
    for m in range(n_mol):
        s = slice(m * n_res, (m + 1) * n_res)
        com = out[s].mean(0)
        out[s] -= np.floor(com / full_box) * full_box
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--temperature', type=float, required=True)
    ap.add_argument('--steps', type=int, default=1_000_000_000)
    ap.add_argument('--max-hours', type=float, default=46.0)
    ap.add_argument('--replicate', type=int, default=0,
                    help='replicate index; offsets seed and output dir')
    a = ap.parse_args()

    T = a.temperature
    tag = f'T{int(round(T))}'
    run_tag = (SALT_TAG + '_' if SALT_TAG else '') + f'z{int(round(Z_MULT))}'
    rep_sfx = '' if a.replicate == 0 else f'_r{a.replicate:02d}'
    outdir = f'run/slab_{run_tag}/{a.variant}/{tag}{rep_sfx}'
    os.makedirs(outdir, exist_ok=True)
    progress_path = f'{outdir}/progress.json'
    partial = f'{outdir}/state_partial.xml'
    final_xml = f'{outdir}/state_final.xml'
    final_pdb = f'{outdir}/last_frame.pdb'
    dcd = f'{outdir}/traj.dcd'

    with open(META) as f:
        meta = json.load(f)
    n_mol = int(meta['n_mol'])
    n_res = int(meta['n_residues'])
    if a.variant not in meta['variants']:
        raise SystemExit(f'unknown variant {a.variant}; have '
                         f'{sorted(meta["variants"])}')
    vspec = meta['variants'][a.variant]
    top = app.PDBFile(vspec['top']).getTopology()

    sys_xml = system_path(meta, a.variant, T)
    with open(sys_xml) as f:
        system = mm.XmlSerializer.deserialize(f.read())
    n_res = system.getNumParticles() // n_mol  # per-variant chain length (META n_residues is Tau5's 119)
    assert n_res * n_mol == system.getNumParticles(), (n_res, n_mol, system.getNumParticles())
    print(f'chain length: {n_res} res x {n_mol} chains')
    for i in range(system.getNumForces()):
        if isinstance(system.getForce(i), mm.MonteCarloBarostat):
            raise SystemExit(f'{sys_xml} has a barostat; slab runs are NVT')

    print(f'model       : HPS-T (temperature-specific system)')
    print(f'variant     : {a.variant}  {vspec.get("subs") or "wild type"}')
    print(f'temperature : {T} K')
    print(f'system      : {sys_xml}')
    print(f'topology    : {vspec["top"]}')

    done = 0
    if os.path.exists(progress_path):
        with open(progress_path) as f:
            done = int(json.load(f).get('steps_done', 0))

    _seed = seed_state_path(a.variant)
    print(f'seed state  : {_seed}')
    with open(_seed) as f:
        seed = mm.XmlSerializer.deserialize(f.read())
    bv = seed.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    box_l = np.array([float(bv[i, i]) for i in range(3)])
    new_c = box_l[2] * Z_MULT
    if min(box_l[0], box_l[1]) < 2 * DH_CUTOFF_NM:
        raise SystemExit(f'xy {box_l[:2]} nm is below twice the '
                         f'{DH_CUTOFF_NM} nm cutoff')

    print(f'seed box    : {np.round(box_l, 3)} nm')
    print(f'slab box    : {box_l[0]:.3f} x {box_l[1]:.3f} x {new_c:.3f} nm '
          f'(z x{Z_MULT})')
    print(f'total steps : {a.steps} ({a.steps * DT_FS / 1e6:.0f} ns)  '
          f'already done {done}')

    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(box_l[0], 0, 0) * unit.nanometer,
        mm.Vec3(0, box_l[1], 0) * unit.nanometer,
        mm.Vec3(0, 0, new_c) * unit.nanometer)

    seed_int = int(round(T)) * 1000 + 7 + a.replicate * 101
    integ = mm.LangevinMiddleIntegrator(T * unit.kelvin,
                                        FRICTION / unit.picosecond,
                                        DT_FS * unit.femtosecond)
    integ.setRandomNumberSeed(seed_int)
    sim = app.Simulation(top, system, integ,
                         mm.Platform.getPlatformByName('CUDA'),
                         {'Precision': 'mixed'})

    resumable = False
    if done and os.path.exists(partial):
        try:
            with open(partial) as f:
                st = mm.XmlSerializer.deserialize(f.read())
            resumable = True
        except Exception as exc:
            print(f'checkpoint {partial} unreadable ({exc}); restarting')
            done = 0
    if resumable:
        print(f'resuming from {partial} at {done} steps')
        sim.context.setPeriodicBoxVectors(*st.getPeriodicBoxVectors())
        sim.context.setPositions(st.getPositions())
        sim.context.setVelocities(st.getVelocities())
    else:
        coord = make_whole_and_center(
            np.array(seed.getPositions().value_in_unit(unit.nanometer)),
            box_l, n_mol, n_res, new_c)
        span = coord.max(0) - coord.min(0)
        print(f'condensate span : {np.round(span, 2)} nm')
        print(f'z occupancy     : {span[2] / new_c * 100:.0f}% of the box')
        sim.context.setPeriodicBoxVectors(
            mm.Vec3(box_l[0], 0, 0) * unit.nanometer,
            mm.Vec3(0, box_l[1], 0) * unit.nanometer,
            mm.Vec3(0, 0, new_c) * unit.nanometer)
        sim.context.setPositions(coord * unit.nanometer)
        print('minimizing')
        sim.minimizeEnergy()
        sim.context.setVelocitiesToTemperature(T * unit.kelvin, seed_int + 4)

    sim.context.setTime(0.0)
    if done > 0 and os.path.exists(dcd):
        import dcd_trim; dcd_trim.trim(dcd, done // DCD_EVERY)
    sim.reporters.append(app.DCDReporter(dcd, DCD_EVERY, enforcePeriodicBox=True,
                                         append=os.path.exists(dcd) and done > 0))
    sim.reporters.append(app.StateDataReporter(
        sys.stdout, REPORT, step=True, time=True, potentialEnergy=True,
        kineticEnergy=True, totalEnergy=True, temperature=True, speed=True))

    def checkpoint(steps_done):
        sim.saveState(partial + '.tmp')
        os.replace(partial + '.tmp', partial)
        with open(progress_path + '.tmp', 'w') as fh:
            json.dump({'steps_done': steps_done, 'temperature': T,
                       'variant': a.variant}, fh, indent=2)
        os.replace(progress_path + '.tmp', progress_path)

    t0 = walltime.time()
    budget = a.max_hours * 3600.0
    last_save = done
    while done < a.steps:
        n = int(min(CHUNK, a.steps - done))
        sim.step(n)
        done += n
        if done - last_save >= SAVE_EVERY:
            checkpoint(done)
            last_save = done
            print(f'    checkpoint at {done} steps '
                  f'({done * DT_FS / 1e6:.0f} ns)', flush=True)
        if done < a.steps and walltime.time() - t0 > budget:
            checkpoint(done)
            print(f'\nbudget reached at {done}/{a.steps} steps')
            print('INCOMPLETE -- resubmit to continue')
            return 0

    sim.saveState(final_xml)
    with open(progress_path, 'w') as f:
        json.dump({'steps_done': done, 'temperature': T,
                   'variant': a.variant, 'complete': True}, f, indent=2)
    st = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
    with open(final_pdb, 'w') as f:
        app.PDBFile.writeFile(sim.topology, st.getPositions(), f)
    print(f'\nSLAB COMPLETE  {a.variant} at {T} K')
    print(f'  {dcd}\n  {final_xml}\n  {final_pdb}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
