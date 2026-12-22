import sys, itertools, pandas as pd
sys.path.insert(0, "scripts"); from features import features
AROM = set("FWY"); bb = pd.read_csv("backbones.csv")
def mutate(s, idxs, to="S"):
    L = list(s)
    for i in idxs: L[i] = to
    return "".join(L)
out = []
for _, r in bb.iterrows():
    bid, seq = r.backbone_id, r.sequence; L = len(seq); pos = [i for i, a in enumerate(seq) if a in AROM]
    rows = [(f"{bid}_A_s{i}", [i], "A_single", round(i/L, 3)) for i in pos]
    rows += [(f"{bid}_B_s{i}_{j}", [i, j], "B_pair", round((i+j)/2/L, 3)) for i, j in itertools.combinations(pos, 2) if 0 < j-i <= 40]
    for name, idxs, camp, fr in rows:
        ms = mutate(seq, idxs); f = features(ms)
        f.update(backbone_id=bid, name=name, sequence=ms, campaign=camp, frac_pos=fr,
                 subs="/".join(f"{seq[i]}{i+1}S" for i in idxs))
        out.append(f)
df = pd.DataFrame(out); df.to_csv("candidates.csv", index=False)
print(f"{len(df)} candidates across {df.backbone_id.nunique()} backbones")
print(df.groupby(["backbone_id", "campaign"]).size().to_string())
