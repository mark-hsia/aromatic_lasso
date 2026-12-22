"""Agent builder: aromatic-edit variant of a backbone WITHOUT re-running openabc. Copies the backbone's
system XML per T and, for each mutated residue, copies mass + all per-particle force parameters from an
existing residue of the target type in the same system. --selftest must reproduce A1_LCD_cen exactly."""
import os, sys, json, argparse, shutil
import openmm as mm, openmm.app as app
from aa_common import p, atomic_json, log, cfg
T3 = dict(A='ALA',R='ARG',N='ASN',D='ASP',C='CYS',Q='GLN',E='GLU',G='GLY',H='HIS',I='ILE',L='LEU',K='LYS',M='MET',F='PHE',P='PRO',S='SER',T='THR',W='TRP',Y='TYR',V='VAL')
def META(): return p("inputs", f"build_meta_{cfg()['salt_tag']}.json")
def mutate_pdb(src, dst, L, subs):
    out, g, last = [], -1, None
    for line in open(src):
        if line.startswith(("ATOM", "HETATM")):
            key = (line[21], line[22:27])
            if key != last: g += 1; last = key
            i = g % L
            if i in subs:
                old, new = subs[i]
                assert line[17:20] == T3[old], f"{src}: residue {i+1} is {line[17:20]}, expected {T3[old]}"
                line = line[:17] + T3[new] + line[20:]
        out.append(line)
    open(dst, "w").writelines(out); return g + 1
def mutate_system(src_xml, seq, subs, n_mol):
    S = mm.XmlSerializer.deserialize(open(src_xml).read()); L = len(seq)
    assert S.getNumParticles() == n_mol * L, (S.getNumParticles(), n_mol, L)
    for i, (old, new) in subs.items():
        ref = next((j for j, a in enumerate(seq) if a == new and j not in subs), None)
        assert ref is not None, f"no reference residue {new} in backbone"
        for m in range(n_mol):
            a, r = m * L + i, m * L + ref
            S.setParticleMass(a, S.getParticleMass(r))
            for k in range(S.getNumForces()):
                f = S.getForce(k)
                if isinstance(f, mm.CustomNonbondedForce): f.setParticleParameters(a, f.getParticleParameters(r))
                elif isinstance(f, mm.NonbondedForce): f.setParticleParameters(a, *f.getParticleParameters(r))
    return S
def build(name, backbone, subs_list, temps=None, register=True):
    c = cfg(); temps = temps or c["build_temps"]
    meta = json.load(open(META())); bb = meta["variants"][backbone]; seq = bb["sequence"]; L = len(seq); n_mol = int(meta["n_mol"])
    subs = {}
    for s in subs_list:
        old, pos, new = s[0], int(s[1:-1]), s[-1]
        assert seq[pos - 1] == old, f"{backbone} pos {pos} is {seq[pos-1]} not {old}"; subs[pos - 1] = (old, new)
    mseq = "".join(subs[i][1] if i in subs else a for i, a in enumerate(seq))
    d = p(f"inputs_{name}"); os.makedirs(d, exist_ok=True)
    ca, top = f"inputs_{name}/init_{name}_CA.pdb", f"inputs_{name}/start_multi_{name}.pdb"
    assert mutate_pdb(p(bb["ca"]), p(ca), L, subs) == L
    assert mutate_pdb(p(bb["top"]), p(top), L, subs) == L * n_mol
    seed = p(d, "seed_state.xml")
    if not os.path.lexists(seed): os.symlink(os.path.relpath(p(f"inputs_{backbone}", "seed_state.xml"), d), seed)
    systems = {}
    for T in temps:
        out = p("run", f"systems_{c['salt_tag']}", name, f"system_T{int(T)}.xml"); os.makedirs(os.path.dirname(out), exist_ok=True)
        S = mutate_system(p(bb["systems"][f"{float(T)}"]["path"]), seq, subs, n_mol); open(out, "w").write(mm.XmlSerializer.serialize(S))
        systems[f"{float(T)}"] = {"path": os.path.relpath(out, p()), "contact_energy_seed": None,
                                  "system_mass_amu": float(sum(S.getParticleMass(i)._value for i in range(S.getNumParticles())))}
    entry = {"ca": ca, "top": top, "subs": subs_list, "sequence": mseq, "systems": systems, "backbone": backbone, "built_by": "build_variant.py"}
    atomic_json(p(d, "build_meta.json"), {"name": name, "sequence": mseq, "wt_sequence": seq, "backbone": backbone, "n_residues": L,
                                          "n_mol": n_mol, "substitutions": subs_list, "note": "agent-built; reuses backbone seed"})
    if register:
        meta = json.load(open(META())); entry["systems"] = {**meta["variants"].get(name, {}).get("systems", {}), **entry["systems"]}; meta["variants"][name] = entry; atomic_json(META(), meta)
    log(f"built {name} ({backbone} {'/'.join(subs_list)}) T={temps}"); return entry
def selftest():
    e = build("selftest_A1cen", "A1_LCD", ["F69S"], temps=[360], register=False)
    a = open(p(e["systems"]["360.0"]["path"])).read(); b = open(p("run/systems_hs500/A1_LCD_cen/system_T360.xml")).read()
    r1 = [r.name for r in app.PDBFile(p(e["top"])).topology.residues()]
    r2 = [r.name for r in app.PDBFile(p("inputs_A1_LCD_cen/start_multi_A1_LCD_cen.pdb")).topology.residues()]
    print("SELFTEST system XML identical to openabc-built A1_LCD_cen:", a == b); print("SELFTEST topology residues identical:", r1 == r2)
    if a != b:
        diff = [(i, x, y) for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())) if x != y]
        print(f"{len(diff)} differing lines; first 5:")
        for i, x, y in diff[:5]: print(" ", i, "\n   new:", x.strip()[:160], "\n   ref:", y.strip()[:160])
    shutil.rmtree(p("inputs_selftest_A1cen")); shutil.rmtree(p("run/systems_hs500/selftest_A1cen"))
    return a == b and r1 == r2
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--name"); ap.add_argument("--backbone"); ap.add_argument("--subs", nargs="*")
    a = ap.parse_args()
    if a.selftest: sys.exit(0 if selftest() else 1)
    build(a.name, a.backbone, a.subs)
