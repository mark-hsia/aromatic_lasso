"""Submit the oligomer test: every protein (4 backbones + TAU5*) at its T_ref and each concentration, packed per_job runs per GPU job. --dry prints only."""
import os, sys, json, subprocess, pandas as pd
sys.path.insert(0, "scripts"); import chooser
from importlib import import_module
og = import_module("26_oligo")
c = json.load(open("config.json")); o = og.oc(c); df = pd.read_csv("log.csv"); refs = chooser.ref_temps(df, c, c["backbones"] + ["tau5"])
specs = [f"{b}:{int(T)}:{C:g}" for b, (k, T) in refs.items() if k == "ref" for C in o["conc_uM"]]
todo = [s for s in specs if not og.complete(s)]; skip = sorted(set(c["backbones"] + ["tau5"]) - {b for b, (k, _) in refs.items() if k == "ref"})
jf = os.path.join("results", "oligo", "jobs.json"); jobs = json.load(open(jf)) if os.path.exists(jf) else []
live = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True, text=True).stdout.split() if "--dry" not in sys.argv else []
busy = {s for j in jobs if j["job"] in live for s in j["specs"]}; todo = [s for s in todo if s not in busy]
print(f"oligo specs: {len(specs)} total, {len(todo)} to submit, {len(busy)} already queued/running" + (f"; no T_ref yet: {skip}" if skip else ""))
k = int(o["per_job"]); part = ["--partition", c.get("gpu_partition", "preempt_robust"), "--account", c.get("gpu_account", "robustelli")] + (["--nodelist", c["gpu_nodelist"]] if c.get("gpu_nodelist") else [])
for i in range(0, len(todo), k):
    grp = todo[i:i + k]; cmd = ["sbatch", "--parsable"] + part + ["jobs/oligo.slurm"] + grp
    if "--dry" in sys.argv: print("would run:", " ".join(cmd)); continue
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: print("SUBMIT FAILED:", r.stderr.strip()); sys.exit(1)
    jid = r.stdout.strip().split(";")[0]; jobs.append(dict(job=jid, specs=grp)); print(f"submitted {jid}: {' '.join(grp)}")
os.makedirs(os.path.dirname(jf), exist_ok=True); json.dump(jobs, open(jf, "w"), indent=1)
