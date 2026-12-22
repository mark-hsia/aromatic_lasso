"""Fill data/rg_cache.csv (sequence -> STARLING Rg mean/width, n=100, nm) for every sequence in backbones/log/candidates. Resumable, atomic."""
import os, numpy as np, pandas as pd
from starling import generate
N, CK, CACHE = 100, 10, "data/rg_cache.csv"
seqs = []
for f in ("backbones.csv", "log.csv", "candidates.csv"):
    if os.path.exists(f): seqs += pd.read_csv(f)["sequence"].dropna().tolist()
cache = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=["sequence", "rg_mean_nm", "rg_width_nm", "n_conformations"])
todo = [s for s in dict.fromkeys(seqs) if s not in set(cache.sequence)]; rows = []
print(f"{len(todo)} to do, {len(cache)} cached", flush=True)
def flush():
    global cache, rows
    if rows: cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True); rows = []
    cache.to_csv(CACHE + ".tmp", index=False); os.replace(CACHE + ".tmp", CACHE)
for k, s in enumerate(todo, 1):
    r = np.asarray(generate(s, conformations=N, return_single_ensemble=True).radius_of_gyration(return_mean=False), dtype=float) / 10.0
    rows.append(dict(sequence=s, rg_mean_nm=float(r.mean()), rg_width_nm=float(r.std(ddof=1)), n_conformations=N))
    if k % CK == 0: flush(); print(f"  {k}/{len(todo)}", flush=True)
flush(); print("done", len(cache), flush=True)
