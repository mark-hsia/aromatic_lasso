"""Stickiness-sensitivity variant: the backbone WT with every contact energy (force group 2) scaled by `scale`.
Checked before writing: contact energy of the seed configuration must scale by exactly `scale`."""
import os, json, shutil, openmm as mm, openmm.unit as u
from aa_common import p, cfg, log, atomic_json
from build_variant import mutate_pdb, META
def scaled_system(src_xml, scale, group=2):
    S = mm.XmlSerializer.deserialize(open(src_xml).read()); n = 0
    for k in range(S.getNumForces()):
        f = S.getForce(k)
        if isinstance(f, mm.CustomNonbondedForce) and f.getForceGroup() == group:
            first, sep, rest = f.getEnergyFunction().partition(";")
            f.setEnergyFunction(f"{scale!r}*({first}){sep}{rest}"); n += 1
    assert n == 1, f"expected one contact force in group {group}, found {n}"
    return S
def group_energy(S, pos, box, group=2):
    ctx = mm.Context(S, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(mm.Vec3(box[0], 0, 0), mm.Vec3(0, box[1], 0), mm.Vec3(0, 0, box[2])); ctx.setPositions(pos)
    return ctx.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
def build_eps(name, backbone, T, scale, register=True):
    c = cfg(); meta = json.load(open(META())); bb = meta["variants"][backbone]; seq = bb["sequence"]; L = len(seq); n_mol = int(meta["n_mol"])
    d = p(f"inputs_{name}"); os.makedirs(d, exist_ok=True)
    ca, top = f"inputs_{name}/init_{name}_CA.pdb", f"inputs_{name}/start_multi_{name}.pdb"
    assert mutate_pdb(p(bb["ca"]), p(ca), L, {}) == L and mutate_pdb(p(bb["top"]), p(top), L, {}) == L * n_mol
    src_seed = p(f"inputs_{backbone}", "seed_state.xml")
    if not os.path.exists(src_seed): src_seed = p("inputs", "seed_state.xml")
    sd = p(d, "seed_state.xml")
    if os.path.lexists(sd): os.remove(sd)
    os.symlink(os.path.relpath(src_seed, d), sd)
    src = p(bb["systems"][f"{float(T)}"]["path"]); S0 = mm.XmlSerializer.deserialize(open(src).read()); S = scaled_system(src, scale)
    st = mm.XmlSerializer.deserialize(open(src_seed).read()); bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    box = [float(bv[i, i]) for i in range(3)]; e0, e1 = group_energy(S0, st.getPositions(), box), group_energy(S, st.getPositions(), box)
    assert e0 != 0 and abs(e1 / e0 - scale) < 1e-6, f"contact energy did not scale: {e0} -> {e1}"
    out = p("run", f"systems_{c['salt_tag']}", name, f"system_T{int(T)}.xml"); os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write(mm.XmlSerializer.serialize(S))
    entry = {"ca": ca, "top": top, "subs": [], "sequence": seq, "backbone": backbone, "eps_scale": scale, "built_by": "build_eps.py",
             "systems": {f"{float(T)}": {"path": os.path.relpath(out, p()), "contact_energy_seed": e1, "system_mass_amu": None}}}
    if register:
        meta = json.load(open(META())); meta["variants"][name] = entry; atomic_json(META(), meta)
        atomic_json(p(d, "build_meta.json"), {"name": name, "sequence": seq, "backbone": backbone, "eps_scale": scale, "note": "WT, all contact energies scaled"})
    log(f"built {name}: {backbone} WT at {T} K, contact energies x{scale} (check: energy ratio {e1 / e0:.6f})")
    return entry, e0, e1
def selftest():
    meta = json.load(open(META())); bb = "A1_LCD"; T = 330
    _, e0, e1 = build_eps("selftest_eps", bb, T, 1.02, register=False)
    shutil.rmtree(p("inputs_selftest_eps")); shutil.rmtree(p("run", f"systems_{cfg()['salt_tag']}", "selftest_eps"))
    print(f"SELFTEST eps: A1 contact energy {e0:.1f} -> {e1:.1f} kJ/mol (ratio {e1 / e0:.6f}, expected 1.020000)")
if __name__ == "__main__": selftest()
