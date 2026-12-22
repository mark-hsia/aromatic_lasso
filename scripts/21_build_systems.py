#!/usr/bin/env python3
"""Build one HPS-T system per (sequence, temperature).

HPS-T bakes lambda_ij(T) into a Discrete2DFunction at build time, so each
temperature needs its own serialised System. Everything except the contact
term is identical to HPS: harmonic bonds (openabc defaults) and Debye-Huckel
with ldby = 1 nm, dielectric 80, matching eq 4 and eq 5 of the paper.

The contact term reproduces openabc's add_contacts exactly, substituting
lambda_map_at(T) for the fixed KR map. sigma is temperature independent, so the
Ashbaugh-Hatch cutoff (4*max sigma = 2.712 nm) is the same at every T.

Validation, before any system is written:
  1. custom force path with the plain KR map vs openabc add_contacts('KR',
     mu=1, delta=0) -- force-group-2 energies must agree to machine precision.
  2. lambda_ij(T) spot-checked against KR_LAMBDA + E(type, T) by hand.
  3. lambda_ij(T_ref) vs the KR map -- small, non-zero (0.0018 in lambda).
"""
import json
import os
import sys

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

import openabc.forcefields.functional_terms as functional_terms
from openabc.forcefields import HPSModel
from openabc.forcefields.parsers import HPSParser
from openabc.lib import _amino_acids

import hpst

# 0.2 kcal/mol in kJ/mol, bit-identical to openabc's add_contacts default
EPSILON = 0.2 * 4.184

BOX_L = 50.0          # nm; the slab script overrides this
N_MOL = 50
TEMPERATURES = [260.0, 280.0, 300.0, 330.0, 360.0]
# Debye length (nm) -> ionic strength.  1.0 nm ~ 94 mM (openabc default, the
# original runs); 0.434 nm ~ 500 mM (Basu/Bielskute helicity-series salt).
LDBY_NM = float(os.environ.get('HPST_LDBY_NM', '1.0'))
SALT_TAG = os.environ.get('HPST_SALT_TAG', '')  # '' = default salt, or e.g. 'hs500'

WT_SEQ = ('AAGSSGTLELPSTLSLYKSGALDEAAAYQSRDYYNFPLALAGPPPPPPPPHPHARIKLEN'
          'PLDYGSAWAAAAAQCRYGDLASLHGAGAAGPGSGSPSAAASSSWHTLFTAEEGQLYGPC')
MUT_SEQ = ('AAGSSGTLELPSTLSLYKSGALDEAAAYQSRDYYNFPLALAGPPPPPPPPHPHARIKLEN'
           'PLDYGSAAAAAAAQCRYGDLASLHGAGAAGPGSGSPSAAASSSAHTLFTAEEGQLYGPC')

VARIANTS = {
    'WT': dict(ca='inputs/WT_monomer_CA.pdb', top='inputs/WT_50chains.pdb',
               seq=WT_SEQ, subs=[]),
    'W397A_W433A': dict(ca='inputs/MUT_monomer_CA.pdb',
                        top='inputs/MUT_50chains.pdb', seq=MUT_SEQ,
                        subs=['W397A', 'W433A'],
                        construct_numbering=['W68A', 'W104A']),
    'allAroS': dict(ca='inputs_allAroS/init_TAU5s_allAroS_CA.pdb',
                    top='inputs_allAroS/start_multi_TAU5s_allAroS.pdb',
                    seq=''.join('S' if c in 'FWY' else c for c in WT_SEQ),
                    subs=['all F/W/Y->S (11 subs)']),
}
import json as _json
for _name in ('R2aroS','R3aroS','R2R3aroS','allAroSH'):
    _m=_json.load(open(f'inputs_{_name}/build_meta.json'))
    VARIANTS[_name]=dict(ca=_m['ca_pdb'], top=_m['system_pdb'],
                         seq=_m['sequence'], subs=_m['substitutions'])
for _name in ('h2SA','h3A','C404Y'):
    _m=_json.load(open(f'inputs_{_name}/build_meta.json'))
    VARIANTS[_name]=dict(ca=_m['ca_pdb'], top=_m['system_pdb'],
                         seq=_m['sequence'], subs=_m['substitutions'])
for _name in ('A1_LCD','DDX4_N1','FUS_LCD','TDP43_CTD',
              'A1_LCD_cen','DDX4_N1_cen','FUS_LCD_cen','TDP43_CTD_cen'):
    _m=_json.load(open(f'inputs_{_name}/build_meta.json'))
    VARIANTS[_name]=dict(ca=_m['ca_pdb'], top=_m['system_pdb'],
                         seq=_m['sequence'], subs=_m.get('substitutions',[]))

SEED = 'inputs/seed_state.xml'
OUTROOT = 'run/systems' + (('_' + SALT_TAG) if SALT_TAG else '')

T2O = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
       'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
       'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
       'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}


def contacts_force(model, lambda_map, sigma_map, force_group=2):
    """openabc's add_contacts with an arbitrary lambda map."""
    atom_types = [_amino_acids.index(x) for x in model.atoms['resname'].tolist()]
    return functional_terms.ashbaugh_hatch_term(
        atom_types=atom_types,
        df_exclusions=model.exclusions,
        use_pbc=model.use_pbc,
        epsilon=EPSILON,
        sigma_ah_map=sigma_map,
        lambda_ah_map=lambda_map,
        force_group=force_group,
    )


def base_model(spec):
    """HPSModel with topology, bonds and DH, but no contact term yet."""
    parser = HPSParser(spec['ca'])
    model = HPSModel()
    for _ in range(N_MOL):
        model.append_mol(parser)
    top = app.PDBFile(spec['top']).getTopology()
    model.create_system(top, box_a=BOX_L, box_b=BOX_L, box_c=BOX_L)
    model.add_protein_bonds(force_group=1)
    return model, top


def check_sequence(spec):
    top = app.PDBFile(spec['top']).getTopology()
    chains = list(top.chains())
    bad = [i for i, c in enumerate(chains)
           if ''.join(T2O.get(r.name, 'X') for r in c.residues()) != spec['seq']]
    n_atoms = top.getNumAtoms()
    print(f"    chains {len(chains)}, atoms {n_atoms}, "
          f"sequence matches {len(chains) - len(bad)}/{len(chains)}")
    if bad or len(chains) != N_MOL or n_atoms != N_MOL * len(spec['seq']):
        raise SystemExit(f"    topology check failed for {spec['top']}")


def seed_positions_box():
    with open(SEED) as f:
        st = mm.XmlSerializer.deserialize(f.read())
    bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    if np.abs(bv - np.diag(np.diag(bv))).max() > 1e-9:
        raise SystemExit('seed box is not diagonal')
    return st.getPositions(), np.array([float(bv[i, i]) for i in range(3)])


def group2_energy(system, top, positions, box):
    integrator = mm.VerletIntegrator(1.0 * unit.femtosecond)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName('CPU'))
    ctx.setPeriodicBoxVectors(mm.Vec3(box[0], 0, 0) * unit.nanometer,
                              mm.Vec3(0, box[1], 0) * unit.nanometer,
                              mm.Vec3(0, 0, box[2]) * unit.nanometer)
    ctx.setPositions(positions)
    e = ctx.getState(getEnergy=True, groups={2}).getPotentialEnergy()
    val = e.value_in_unit(unit.kilojoule_per_mole)
    del ctx, integrator
    return val


def validate(spec, positions, box):
    aas, kr_diag, sigma_map = hpst.kr_maps()
    kr_map = 0.5 * (kr_diag[:, None] + kr_diag[None, :])

    print('  [1] custom force path vs openabc add_contacts (KR, mu=1, delta=0)')
    m_custom, top = base_model(spec)
    m_custom.system.addForce(contacts_force(m_custom, kr_map, sigma_map))
    m_custom.add_dh_elec(force_group=3)
    e_custom = group2_energy(m_custom.system, top, positions, box)

    m_ref, _ = base_model(spec)
    m_ref.add_contacts('KR', epsilon=EPSILON, mu=1, delta=0, force_group=2)
    m_ref.add_dh_elec(force_group=3)
    e_ref = group2_energy(m_ref.system, top, positions, box)

    denom = max(abs(e_ref), 1.0)
    rel = abs(e_custom - e_ref) / denom
    print(f"      custom {e_custom:.9f}   openabc {e_ref:.9f}   "
          f"rel diff {rel:.3e}")
    if rel > 1e-9:
        raise SystemExit('      custom contact force does not match openabc')
    print('      PASS')

    print('  [2] lambda_ij(T) spot check against KR + E(type, T)')
    for T in TEMPERATURES:
        lam = hpst.lambda_map_at(T)
        for a, b in (('ALA', 'ALA'), ('ALA', 'ARG'), ('TRP', 'LEU'),
                     ('PRO', 'SER')):
            i, j = aas.index(a), aas.index(b)
            want = 0.5 * ((hpst.KR_LAMBDA[a] + hpst.E(hpst.AA_TYPE[a], T))
                          + (hpst.KR_LAMBDA[b] + hpst.E(hpst.AA_TYPE[b], T)))
            if abs(lam[i, j] - want) > 1e-12:
                raise SystemExit(f'      mismatch {a}-{b} at {T} K')
        print(f"      {T:6.1f} K  ok   lambda_ij range "
              f"[{lam.min():+.3f}, {lam.max():+.3f}]")

    print('  [3] lambda at T_ref vs KR')
    d = np.abs(hpst.lambda_map_at(hpst.T_REF) - kr_map).max()
    print(f"      max |lambda_ij(T_ref) - lambda_ij(KR)| = {d:.6f}")
    if d > 5e-3:
        raise SystemExit('      HPS-T does not reduce to HPS at T_ref')
    print('      PASS')


def main():
    positions, box = seed_positions_box()
    print(f'seed state : {SEED}')
    print(f'  {len(positions)} positions, box {np.round(box, 3)} nm')
    if len(positions) != N_MOL * len(WT_SEQ):
        raise SystemExit('seed position count does not match the topology')

    aas, kr_diag, sigma_map = hpst.kr_maps()
    print(f'epsilon    : {EPSILON:.13f} kJ/mol (0.2 kcal/mol)')
    print(f'AH cutoff  : {4 * sigma_map.max():.3f} nm (sigma is T independent)')

    print('\n=== validation (WT topology) ===')
    validate(VARIANTS['WT'], positions, box)

    meta = {'model': 'HPS-T (Dignon 2019), 3-parameter, on the KR baseline',
            'epsilon_kj_per_mol': EPSILON, 'T_ref_K': hpst.T_REF,
            'temperatures_K': TEMPERATURES, 'n_mol': N_MOL,
            'n_residues': len(WT_SEQ), 'box_l_nm': BOX_L,
            'seed_state': SEED, 'seed_state_source':
            'HPS-Urry 150 K compression (HPS-T is invalid at 150 K)',
            'ah_cutoff_nm': float(4 * sigma_map.max()),
            'ldby_nm': LDBY_NM, 'salt_tag': SALT_TAG,
            'variants': {}, 'lambda_by_temperature': {}}

    for T in TEMPERATURES:
        _, lam_i = hpst.lambda_at(T, aas, kr_diag)
        meta['lambda_by_temperature'][str(T)] = {
            a: float(v) for a, v in zip(aas, lam_i)}

    for name, spec in VARIANTS.items():
        print(f'\n=== {name} ===')
        check_sequence(spec)
        outdir = os.path.join(OUTROOT, name)
        os.makedirs(outdir, exist_ok=True)
        entry = {k: v for k, v in spec.items() if k != 'seq'}
        entry['sequence'] = spec['seq']
        entry['systems'] = {}

        for T in TEMPERATURES:
            model, top = base_model(spec)
            model.system.addForce(
                contacts_force(model, hpst.lambda_map_at(T), sigma_map))
            model.add_dh_elec(ldby=LDBY_NM * unit.nanometer, force_group=3)
            for i in range(model.system.getNumForces()):
                if isinstance(model.system.getForce(i), mm.MonteCarloBarostat):
                    raise SystemExit('barostat present; slab runs are NVT')
            path = os.path.join(outdir, f'system_T{int(round(T))}.xml')
            model.save_system(path)
            masses = [model.system.getParticleMass(i).value_in_unit(unit.dalton)
                      for i in range(model.system.getNumParticles())]
            if model.system.getNumParticles() == len(positions):
                e = group2_energy(model.system, top, positions, box)
                etxt = f'E_contacts(seed) {e:12.1f} kJ/mol'
            else:
                e = None
                etxt = 'E_contacts(seed) n/a (seed is Tau5 geometry)'
            print(f'    T={T:6.1f} K  forces {model.system.getNumForces()}  '
                  f'mass {np.sum(masses):.0f} amu  {etxt}  -> {path}')
            entry['systems'][str(T)] = dict(path=path, contact_energy_seed=e,
                                            system_mass_amu=float(np.sum(masses)))
        meta['variants'][name] = entry

    with open('inputs/build_meta' + (('_'+SALT_TAG) if SALT_TAG else '') + '.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print('\nwrote inputs/build_meta.json')
    print('OK -- six systems built')
    return 0


if __name__ == '__main__':
    sys.exit(main())
