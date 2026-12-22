#!/usr/bin/env python3
"""Build monomer, 50-chain box, and compressed seed for an ARBITRARY backbone.

Generalizes 00_build_initial.py + 01_prep.py (from the archived Urry tree) to
any sequence, keeping every physical parameter identical so new backbones are
prepared exactly as Tau5 was. The seed is a positions-only starting geometry;
the production HPS-T slab re-equilibrates density at fixed volume (first 5 us
discarded), so Urry compression here is correct and matches how Tau5's own
z20 runs were seeded.

  python 14_build_backbone.py FUS_LCD <seq>  [--max-hours 11]

Produces inputs_<name>/ : init_<name>_CA.pdb, start_multi_<name>.pdb,
build_meta.json, and run/prep_<name>/state_npt_lowT.xml (the seed).
Register <name> in 21_build_systems.py, then run 22_slab.py as usual.
"""
import argparse, json, os, sys
import numpy as np
import openmm as mm, openmm.app as app, openmm.unit as unit
from openabc.forcefields import HPSModel
from openabc.forcefields.parsers import HPSParser
from openabc.utils.helper_functions import build_straight_CA_chain, write_pdb
from openabc.utils.insert import insert_molecules

N_MOL, BOX_L, R0, INSERT_RADIUS = 50, 50.0, 0.38, 0.5
PRESSURE = 1.0 * unit.bar
SEED = 20260814
DH_CUTOFF_NM = 3.5
# identical to the archived 01_prep.py
STAGES = [('nvt', 300.0, 10.0, 0.01, 10_000_000, False),
          ('npt_lowT', 150.0, 20.0, 0.50, 12_500_000, True)]
CHUNK = 100_000

THREE2ONE = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
             'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
             'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def build_box(name, seq, outdir):
    ca = f'{outdir}/init_{name}_CA.pdb'
    syspdb = f'{outdir}/start_multi_{name}.pdb'
    meta = f'{outdir}/build_meta.json'
    print(f'sequence length : {len(seq)}   chains : {N_MOL}   box : {BOX_L} nm')
    write_pdb(build_straight_CA_chain(seq, r0=R0), ca, write_TER=True)
    raw = f'{outdir}/_raw_insert_{name}.pdb'
    if not os.path.exists(syspdb):
        print(f'inserting {N_MOL} chains (may be slow for long sequences)...')
        insert_molecules(ca, raw, N_MOL, radius=INSERT_RADIUS,
                         box=[BOX_L, BOX_L, BOX_L], max_n_attempts=int(4e5))
        # insert_molecules writes one undifferentiated atom block (no TER / chain
        # IDs); assign per-molecule chain IDs + residue numbering so the PDB reads
        # as N_MOL chains, mirroring the original 50-chain inputs.
        from openabc.utils import parse_pdb
        import string, numpy as _np
        df = parse_pdb(raw)
        nres = len(seq)
        assert len(df) == N_MOL * nres, f'{len(df)} atoms != {N_MOL}*{nres}'
        ids = list(string.ascii_uppercase + string.ascii_lowercase)
        df = df.copy()
        df['chainID'] = [ids[i // nres] for i in range(len(df))]
        df['resSeq'] = _np.arange(len(df)) % nres + 1
        df['serial'] = _np.arange(len(df)) + 1
        write_pdb(df, syspdb, write_TER=True)
        os.remove(raw)
    pdb = app.PDBFile(syspdb); top = pdb.getTopology()
    chains = list(top.chains())
    bad = [i for i,c in enumerate(chains)
           if ''.join(THREE2ONE.get(r.name,'X') for r in c.residues()) != seq]
    print(f'chains {len(chains)}/{N_MOL}  atoms {top.getNumAtoms()}/'
          f'{N_MOL*len(seq)}  seq-match {len(chains)-len(bad)}/{len(chains)}')
    if bad or len(chains) != N_MOL:
        raise SystemExit(f'box build failed: bad chains {bad[:5]}')
    json.dump({'name':name,'sequence':seq,'n_residues':len(seq),'n_mol':N_MOL,
               'box_l_nm':BOX_L,'r0_nm':R0,'insert_radius_nm':INSERT_RADIUS,
               'ca_pdb':ca,'system_pdb':syspdb}, open(meta,'w'), indent=2)
    return ca, syspdb

def compress(name, ca, syspdb, rundir, max_hours):
    import time as wt
    t0 = wt.time(); budget = max_hours*3600.0
    sysxml = f'{rundir}/system.xml'
    parser = HPSParser(ca); model = HPSModel()
    for _ in range(N_MOL): model.append_mol(parser)
    pdb = app.PDBFile(syspdb); top = pdb.getTopology()
    model.create_system(top, box_a=BOX_L, box_b=BOX_L, box_c=BOX_L)
    model.add_protein_bonds(force_group=1)
    model.add_contacts('Urry', mu=1, delta=0.08, force_group=2)  # as Tau5 prep
    model.add_dh_elec(force_group=3)
    model.save_system(sysxml)
    coord = pdb.getPositions()
    prev_state = None
    for idx,(nm,temp,dt,fric,total,baro) in enumerate(STAGES):
        with open(sysxml) as f: system = mm.XmlSerializer.deserialize(f.read())
        if baro: system.addForce(mm.MonteCarloBarostat(PRESSURE, temp*unit.kelvin))
        integ = mm.LangevinMiddleIntegrator(temp*unit.kelvin, fric/unit.picosecond,
                                            dt*unit.femtosecond)
        integ.setRandomNumberSeed(SEED+idx)
        sim = app.Simulation(top, system, integ,
                             mm.Platform.getPlatformByName('CUDA'),
                             {'Precision':'mixed'})
        if prev_state is not None:
            st = mm.XmlSerializer.deserialize(open(prev_state).read())
            bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            L = [float(bv[i,i]) for i in range(3)]
            sim.context.setPeriodicBoxVectors(mm.Vec3(L[0],0,0)*unit.nanometer,
                mm.Vec3(0,L[1],0)*unit.nanometer, mm.Vec3(0,0,L[2])*unit.nanometer)
            sim.context.setPositions(st.getPositions())
            sim.context.setVelocitiesToTemperature(temp*unit.kelvin, SEED+idx)
        else:
            sim.context.setPositions(coord); sim.minimizeEnergy()
            sim.context.setVelocitiesToTemperature(temp*unit.kelvin, SEED)
        if baro:
            sim.context.setParameter(mm.MonteCarloBarostat.Temperature(), float(temp))
        print(f'stage {nm}: T={temp} dt={dt} baro={baro} {total*dt/1e6:.0f} ns')
        done = 0
        while done < total:
            n = int(min(CHUNK, total-done)); sim.step(n); done += n
            if wt.time()-t0 > budget:
                raise SystemExit(f'budget reached mid-{nm} at {done}/{total}; '
                                 f'raise --max-hours and rerun (no resume in this build)')
        out = f'{rundir}/state_{nm}.xml'; sim.saveState(out); prev_state = out
        bv = sim.context.getState(getPositions=True).getPeriodicBoxVectors(
            asNumpy=True).value_in_unit(unit.nanometer)
        L = [float(bv[i,i]) for i in range(3)]
        print(f'  -> box {L[0]:.2f} x {L[1]:.2f} x {L[2]:.2f} nm')
        if baro:  # sanity: did the compression stay physical?
            if min(L) < 2*DH_CUTOFF_NM:
                raise SystemExit(f'compressed box {min(L):.2f} nm < 2*cutoff '
                                 f'({2*DH_CUTOFF_NM}); backbone may need a larger start box')
            print(f'  compressed density OK (min dim {min(L):.2f} nm)')
        del sim, integ, system
    seed = f'{rundir}/state_npt_lowT.xml'
    print(f'PREP COMPLETE -> {seed}')
    return seed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name'); ap.add_argument('sequence')
    ap.add_argument('--max-hours', type=float, default=11.0)
    a = ap.parse_args()
    seq = a.sequence.strip().upper()
    assert set(seq) <= set(THREE2ONE.values()), f'bad residues: {set(seq)-set(THREE2ONE.values())}'
    outdir = f'inputs_{a.name}'; rundir = f'run/prep_{a.name}'
    os.makedirs(outdir, exist_ok=True); os.makedirs(rundir, exist_ok=True)
    ca, syspdb = build_box(a.name, seq, outdir)
    seed = compress(a.name, ca, syspdb, rundir, a.max_hours)
    # copy seed to the inputs dir where 21/22 expect per-variant seeds
    import shutil; shutil.copy(seed, f'{outdir}/seed_state.xml')
    print(f'seed -> {outdir}/seed_state.xml  (register {a.name} in 21_build_systems.py)')

if __name__ == '__main__':
    sys.exit(main())
