import numpy as np, pandas as pd, os
from localcider.sequenceParameters import SequenceParameters
_KR = None
def _kr():
    global _KR
    if _KR is None:
        d = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "HPS_KR_lambda.csv"))
        _KR = dict(zip(d.residue, d.lambda_kr))
    return _KR
AROM = set("FWY"); AROMH = set("FWYH"); POS = set("KR"); NEG = set("DE")
def _aro_end(s):
    L = len(s); pos = [i for i, a in enumerate(s) if a in AROM]
    return float(np.mean([min(i, L-1-i) for i in pos]) / L) if pos else 0.0
def features(seq, log=None):
    L = len(seq); S = SequenceParameters(seq)
    nfwy = sum(a in AROM for a in seq)
    has_charge = any(a in POS or a in NEG for a in seq)
    if nfwy == 0:
        omega = np.nan
        if log is not None: log.append(f"{seq[:8]}..: omega_aro undefined (nFWY=0) -> NaN")
    else:
        omega = S.get_kappa_X(['F', 'W', 'Y'])
    if not has_charge:
        kappa = np.nan
        if log is not None: log.append(f"{seq[:8]}..: kappa undefined (no charges) -> NaN")
    else:
        kappa = S.get_kappa()
    kr = _kr()
    return {"length": L, "aro_frac": nfwy / L, "aro_frac_fwyh": sum(a in AROMH for a in seq) / L,
            "omega_aro": omega, "aro_end_dist": _aro_end(seq),
            "ncpr": (sum(a in POS for a in seq) - sum(a in NEG for a in seq)) / L,
            "kappa": kappa, "scd": S.get_SCD() if hasattr(S, "get_SCD") else np.nan,
            "hydropathy": float(np.mean([kr[a] for a in seq]))}
if __name__ == "__main__":
    wt = "AAGSSGTLELPSTLSLYKSGALDEAAAYQSRDYYNFPLALAGPPPPPPPPHPHARIKLENPLDYGSAWAAAAAQCRYGDLASLHGAGAAGPGSGSPSAAASSSWHTLFTAEEGQLYGPC"
    aas = wt.replace("Y", "S").replace("W", "S").replace("F", "S"); log = []
    print("WT     :", {k: round(v, 4) for k, v in features(wt, log).items()})
    print("noArom :", {k: round(v, 4) for k, v in features(aas, log).items()})
    print("log    :", log); print("expect WT kappa 0.240, omega 0.962, scd 0.2756")
