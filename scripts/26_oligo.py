"""Oligomer (pre-condensate) test: the WT slab system's chains placed at low concentration in a large cubic box (no slab), same HPS-T force field
and T as the slab runs. Every frame: inter-chain contacts per residue and chain clusters (chains linked by >= nmin bead contacts within rc).
Only these summaries are stored. Resumable: state + accumulators every ckpt_ns. Usage: 26_oligo.py BB:T:CONC_uM [--platform CUDA]"""
import os, sys, json, time, glob, argparse, numpy as np
NA = 6.02214076e23
def oc(c):
    d = dict(conc_uM=[5, 10, 20], length_ns=3000, equil_ns=500, frame_ps=1000, ckpt_ns=10, block_ns=100, rc_nm=1.0, nmin_contacts=2,
             dt_ps=0.01, friction_ps=0.01, per_job=5, seed=1, timeout_h=47)
    d.update(c.get("oligo", {})); return d
def box_nm(n, conc_uM): return (n / (conc_uM * 1e-6 * NA) * 1e24) ** (1.0 / 3.0)
def out_dir(bb, T, C): return os.path.join("results", "oligo", f"{bb}_T{int(round(float(T)))}_c{float(C):g}uM")
def read_ca(path):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path) if l.startswith(("ATOM", "HETATM"))]) / 10.0
def seed_chains(seed_xml, n, L):
    """Each chain's conformation from the slab seed state, unwrapped bond by bond across the periodic box (compact, realistic starting shapes)."""
    import openmm as mm, openmm.unit as u
    st = mm.XmlSerializer.deserialize(open(seed_xml).read()); X = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer); B = np.array([bv[0][0], bv[1][1], bv[2][2]], float)
    assert len(X) == n * L, f"seed has {len(X)} beads, expected {n}x{L}"
    out = []
    for k in range(n):
        c = np.array(X[k * L:(k + 1) * L], float)
        for i in range(1, L):
            d = c[i] - c[i - 1]; c[i] = c[i - 1] + d - B * np.round(d / B)
        out.append(c)
    return out
def place(templates, box, rng, gap=1.0, tries=20000):
    """Random rotation + random position per chain; bounding spheres (periodic) never overlap, so no two beads start closer than gap."""
    T = [t - t.mean(0) for t in templates]; R = [float(np.linalg.norm(t, axis=1).max()) for t in T]
    if 2 * max(R) + gap >= box: raise ValueError(f"box {box:.0f} nm too small for a chain of radius {max(R):.1f} nm")
    ctr, rad, out = [], [], []
    for t, r in sorted(zip(T, R), key=lambda x: -x[1]):
        for _ in range(tries):
            p = rng.uniform(0, box, 3)
            if not ctr: break
            d = np.array(ctr) - p; d -= box * np.round(d / box)
            if np.all(np.linalg.norm(d, axis=1) > np.array(rad) + r + gap): break
        else: raise ValueError(f"could not place {len(T)} chains (radius up to {max(R):.1f} nm) in a {box:.0f} nm box")
        q, rr = np.linalg.qr(rng.standard_normal((3, 3))); q = q @ np.diag(np.sign(np.diag(rr)))
        if np.linalg.det(q) < 0: q[:, 0] *= -1
        ctr.append(p); rad.append(r); out.append(t @ q.T + p)
    return np.vstack(out), max(R)
def analyze(pos, box, L, n, rc, nmin):
    from scipy.spatial import cKDTree
    P = cKDTree(np.mod(pos, box), boxsize=box).query_pairs(rc, output_type="ndarray")
    cnt, occ, hist = np.zeros(L), np.zeros(L), np.zeros(n + 1); code = np.zeros(0, int)
    if len(P):
        ch = P // L; k = ch[:, 0] != ch[:, 1]; P, ch = P[k], ch[k]
        if len(P):
            np.add.at(cnt, P[:, 0] % L, 1); np.add.at(cnt, P[:, 1] % L, 1); np.add.at(occ, np.unique(P.ravel()) % L, 1)
            cd, kk = np.unique(ch.min(1) * n + ch.max(1), return_counts=True); code = cd[kk >= nmin]
    par = list(range(n))
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for x in code:
        ra, rb = root(int(x // n)), root(int(x % n))
        if ra != rb: par[ra] = rb
    _, sizes = np.unique([root(i) for i in range(n)], return_counts=True)
    for s_ in sizes: hist[s_] += 1
    return cnt / n, occ / n, hist, float(sizes[sizes >= 2].sum()) / n, int(sizes.max())
def complete(spec):
    bb, T, C = spec.split(":")
    try: return float(json.load(open(os.path.join(out_dir(bb, T, C), "progress.json")))["ns"]) >= oc(json.load(open("config.json")))["length_ns"] - 1e-6
    except Exception: return False
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("spec", nargs="+"); ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--steps", type=int, default=0, help="smoke test: this many steps, one analysis frame, nothing saved")
    ap.add_argument("--check", action="store_true", help="exit 0 only if every spec is complete"); a = ap.parse_args()
    if a.check: sys.exit(0 if all(complete(s) for s in a.spec) else 1)
    import openmm as mm, openmm.unit as u
    c = json.load(open("config.json")); o = oc(c); bb, T, C = a.spec[0].split(":"); T, C = float(T), float(C)
    meta = json.load(open(os.path.join("inputs", f"build_meta_{c['salt_tag']}.json"))); v = meta["variants"]["WT" if bb == "tau5" else bb]
    seq = v["sequence"]; L = len(seq); n = int(meta["n_mol"]); out = out_dir(bb, T, C); box = box_nm(n, C)
    S = mm.XmlSerializer.deserialize(open(v["systems"][f"{T}"]["path"]).read())
    assert S.getNumParticles() == n * L, f"system has {S.getNumParticles()} particles, expected {n}x{L}"
    for k in range(S.getNumForces()):
        fk = S.getForce(k)
        if hasattr(fk, "getCutoffDistance"):
            x = fk.getCutoffDistance(); x = x.value_in_unit(u.nanometer) if hasattr(x, "value_in_unit") else float(x)
            assert x < box / 2, f"cutoff {x} nm >= half box {box / 2:.1f} nm"
    S.setDefaultPeriodicBoxVectors(mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box))
    integ = mm.LangevinMiddleIntegrator(T * u.kelvin, o["friction_ps"] / u.picosecond, o["dt_ps"] * u.picoseconds); integ.setRandomNumberSeed(int(o["seed"]))
    plat = mm.Platform.getPlatformByName(a.platform)
    ctx = mm.Context(S, integ, plat, {"Precision": "mixed"} if a.platform in ("CUDA", "OpenCL") else {})
    spf = int(round(o["frame_ps"] / o["dt_ps"])); total = int(round(o["length_ns"] * 1000 / o["dt_ps"])); ckpt = int(round(o["ckpt_ns"] * 1000 / o["dt_ps"]))
    fpb = max(1, int(round(o["block_ns"] * 1000 / o["frame_ps"]))); pp = os.path.join(out, "progress.json")
    prog = None if a.steps else (json.load(open(pp)) if os.path.exists(pp) else None)
    if prog and int(prog["step"]) >= total: print(f"{a.spec[0]}: already complete ({prog['ns']:.0f} ns)"); return
    if prog:
        step = int(prog["step"]); ctx.setState(mm.XmlSerializer.deserialize(open(os.path.join(out, f"state_{step}.xml")).read()))
        A = {k: v_ for k, v_ in np.load(os.path.join(out, f"accum_{step}.npz")).items()}; print(f"{a.spec[0]}: resumed at {step * o['dt_ps'] / 1000:.0f} ns")
    else:
        sd = os.path.join(f"inputs_{bb}", "seed_state.xml")
        if bb == "tau5" or not os.path.exists(sd): sd = os.path.join("inputs", "seed_state.xml")
        X0, rmax = place(seed_chains(sd, n, L), box, np.random.default_rng(int(o["seed"])))
        print(f"{a.spec[0]}: start = slab-seed chain shapes (largest chain radius {rmax:.1f} nm) placed in a {box:.0f} nm box")
        ctx.setPositions(u.Quantity(X0, u.nanometer))
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 50 if a.steps else 2000); ctx.setVelocitiesToTemperature(T * u.kelvin, int(o["seed"]))
        step = 0; A = dict(t_ns=np.zeros(0), frac=np.zeros(0), largest=np.zeros(0), bcnt=np.zeros((0, L)), bocc=np.zeros((0, L)),
                           bhist=np.zeros((0, n + 1)), cur_cnt=np.zeros(L), cur_occ=np.zeros(L), cur_hist=np.zeros(n + 1), cur_n=np.zeros(1))
    def save(step):
        os.makedirs(out, exist_ok=True); st = ctx.getState(getPositions=True, getVelocities=True)
        f1 = os.path.join(out, f"state_{step}.xml"); open(f1 + ".tmp", "w").write(mm.XmlSerializer.serialize(st)); os.replace(f1 + ".tmp", f1)
        f2 = os.path.join(out, f"accum_{step}"); np.savez(f2 + ".tmp.npz", **A); os.replace(f2 + ".tmp.npz", f2 + ".npz")
        json.dump(dict(spec=a.spec[0], step=step, ns=step * o["dt_ps"] / 1000, total_ns=o["length_ns"], complete=step >= total, box_nm=box, n_chains=n, L=L,
                       conc_uM=C, T=T, rc_nm=o["rc_nm"], nmin_contacts=o["nmin_contacts"], equil_ns=o["equil_ns"], updated=time.strftime("%Y-%m-%d %H:%M")),
                  open(pp + ".tmp", "w")); os.replace(pp + ".tmp", pp)
        for g in glob.glob(os.path.join(out, "state_*.xml")) + glob.glob(os.path.join(out, "accum_*.npz")):
            if not g.endswith((f"_{step}.xml", f"_{step}.npz")): os.remove(g)
    target = a.steps if a.steps else total; t0 = time.time()
    while step < target:
        k = min(spf, target - step); integ.step(k); step += k
        pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        cnt, occ, hist, frac, lg = analyze(np.asarray(pos), box, L, n, o["rc_nm"], o["nmin_contacts"]); tns = step * o["dt_ps"] / 1000
        A["t_ns"] = np.append(A["t_ns"], tns); A["frac"] = np.append(A["frac"], frac); A["largest"] = np.append(A["largest"], lg)
        if tns > o["equil_ns"]:
            A["cur_cnt"] = A["cur_cnt"] + cnt; A["cur_occ"] = A["cur_occ"] + occ; A["cur_hist"] = A["cur_hist"] + hist; A["cur_n"] = A["cur_n"] + 1
            if A["cur_n"][0] >= fpb:
                m_ = A["cur_n"][0]; A["bcnt"] = np.vstack([A["bcnt"], A["cur_cnt"] / m_]); A["bocc"] = np.vstack([A["bocc"], A["cur_occ"] / m_])
                A["bhist"] = np.vstack([A["bhist"], A["cur_hist"] / m_]); A["cur_cnt"] = 0 * A["cur_cnt"]; A["cur_occ"] = 0 * A["cur_occ"]; A["cur_hist"] = 0 * A["cur_hist"]; A["cur_n"] = 0 * A["cur_n"]
        if not a.steps and (step % ckpt == 0 or step >= target): save(step)
    if a.steps:
        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        print(f"SMOKE OK {a.spec[0]}: {n} chains x {L} in a {box:.0f} nm box ({C:g} uM), {a.steps} steps in {time.time() - t0:.0f} s, energy {e:.1f} kJ/mol finite={np.isfinite(e)}, "
              f"fraction of chains in clusters {frac:.2f}, largest cluster {lg}, contact-bearing residues {int((cnt > 0).sum())}")
if __name__ == "__main__": main()
