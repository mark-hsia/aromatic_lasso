import os, json, subprocess, time
ROOT = os.environ.get("AA_ROOT", os.getcwd())
def p(*a): return os.path.join(ROOT, *a)
def cfg(): return json.load(open(p("config.json")))
def sh(cmd, env=None):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run(cmd, shell=True, cwd=ROOT, text=True, capture_output=True, env=e)
def atomic_json(path, obj):
    json.dump(obj, open(path + ".tmp", "w"), indent=2, default=str); os.replace(path + ".tmp", path)
def atomic_csv(df, path):
    df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"; print(line, flush=True)
    os.makedirs(p("logs"), exist_ok=True); open(p("logs", "agent.log"), "a").write(line + "\n")
def sbatch(args):
    r = sh(f"sbatch --parsable {args}")
    if r.returncode: log(f"SBATCH FAILED: {args}\n{r.stderr.strip()}"); return None
    return r.stdout.strip().split(";")[0]
def active_jobs():
    out = {}
    for l in sh("squeue -h -u $USER -o '%i %j %T'").stdout.splitlines():
        f = l.split()
        if len(f) >= 3: out[f[0]] = (f[1], f[2])
    return out
