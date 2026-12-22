"""Per-residue-type HPS-T stickiness (lambda) read from a built system's contact force (force group 2)."""
import openmm as mm
def residue_lambdas(xml_path, seq, group=2):
    S = mm.XmlSerializer.deserialize(open(xml_path).read())
    F = [S.getForce(k) for k in range(S.getNumForces()) if isinstance(S.getForce(k), mm.CustomNonbondedForce) and S.getForce(k).getForceGroup() == group]
    if len(F) != 1: raise RuntimeError(f"expected one contact force in group {group}, found {len(F)}")
    f = F[0]; pn = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
    tn = [f.getTabulatedFunctionName(k) for k in range(f.getNumTabulatedFunctions())]; out = {}
    lk = [k for k, x in enumerate(pn) if "lam" in x.lower()]
    if lk:
        for i, a in enumerate(seq): out.setdefault(a, float(f.getParticleParameters(i)[lk[0]]))
        return out, f"per-particle parameter '{pn[lk[0]]}'"
    tk = [k for k, x in enumerate(tn) if "lam" in x.lower()]; ik = [k for k, x in enumerate(pn) if any(s in x.lower() for s in ("type", "id", "index"))]
    if tk and ik:
        nx, ny, vals = f.getTabulatedFunction(tk[0]).getFunctionParameters()
        for i, a in enumerate(seq):
            t = int(round(f.getParticleParameters(i)[ik[0]])); out.setdefault(a, float(vals[t + nx * t]))
        return out, f"table '{tn[tk[0]]}' indexed by '{pn[ik[0]]}'"
    raise RuntimeError(f"lambda not found. per-particle {pn}; tables {tn}; energy: {f.getEnergyFunction()[:400]}")
