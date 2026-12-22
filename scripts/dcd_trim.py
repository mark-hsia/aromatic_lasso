"""Trim an OpenMM DCD back to its checkpoint (frames written after the last checkpoint, or a half-written
frame, are removed) so a resumed run appends cleanly. Usage: dcd_trim.py --check  (read-only report)."""
import os, sys, json, struct, glob, re
H = 276
def info(path):
    sz = os.path.getsize(path)
    with open(path, "rb") as h:
        h.seek(8); nh = struct.unpack("<i", h.read(4))[0]
        h.seek(48); cell = struct.unpack("<i", h.read(4))[0]
        h.seek(268); N = struct.unpack("<i", h.read(4))[0]
    fb = (56 if cell else 0) + 3 * (8 + 4 * N)
    return dict(size=sz, header_frames=nh, cell=cell, natoms=N, fb=fb, n=(sz - H) // fb, rem=(sz - H) % fb)
def trim(path, K):
    d = info(path)
    if d["n"] < K: print(f"dcd_trim: {path} has {d['n']} frames < checkpoint {K}; leaving as is", flush=True); return d["n"]
    if d["n"] == K and d["rem"] == 0: return K
    with open(path, "r+b") as h:
        h.seek(12); fs, iv = struct.unpack("<2i", h.read(8))
        h.truncate(H + K * d["fb"]); h.seek(8); h.write(struct.pack("<i", K)); h.seek(20); h.write(struct.pack("<i", fs + K * iv))
    print(f"dcd_trim: {path} {d['n']} frames (+{d['rem']} stray bytes) -> {K} (checkpoint)", flush=True); return K
if __name__ == "__main__" and "--check" in sys.argv:
    E = int(re.search(r"DCD_EVERY\s*=\s*([\d_]+)", open("scripts/22_slab.py").read()).group(1).replace("_", ""))
    for pj in sorted(glob.glob("run/slab_hs500_z20/*/T*/progress.json")):
        d0 = os.path.dirname(pj); f = os.path.join(d0, "traj.dcd")
        if os.path.islink(os.path.dirname(d0)) or not os.path.exists(f): continue
        pr = json.load(open(pj))
        if pr.get("complete"): continue
        K = pr["steps_done"] // E; d = info(f)
        flag = "MISALIGNED" if d["rem"] else ("extra frames" if d["n"] > K else "ok")
        print(f"{d0:45} ckpt {K:6} dcd {d['n']:6} hdr {d['header_frames']:6} cell {d['cell']} rem {d['rem']:6}  {flag}")
