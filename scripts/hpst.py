#!/usr/bin/env python3
"""HPS-T temperature-dependent hydropathy (Dignon, Zheng, Kim & Mittal,
ACS Cent. Sci. 2019, 5, 821-830).

lambda_i(T) = lambda_i,HPS + E_X(T)

where X is the amino acid type (Table 1) and E_X is the type-specific parabola
of eq 7a-e, already folded with the 3-parameter model's alpha and T_shift.
lambda_i,HPS is the Kapcha-Rossky scale of the original HPS model, which is
openabc's 'KR' parameter set.

Two notes on the transcription of eq 7:

* The polar linear coefficient is NEGATIVE (-0.067679 T). Printed with a plus
  sign it gives +40.16 at T_ref instead of zero, so HPS-T would not reduce to
  HPS at the reference temperature. All five corrections vanish at
  T_ref = 296.7 K (Table 2, 3-parameter model), which is the check enforced
  below.
* sigma is temperature independent, so the Ashbaugh-Hatch cutoff (4*max sigma)
  is the same at every temperature.

The parabolas are extrapolations outside roughly 250-500 K. At 150 K the
hydrophobic correction is about -8.2, which would drive lambda far negative and
make hydrophobic residues strongly repulsive; do not use HPS-T for the low
-temperature compression stage.
"""
import os

import numpy as np
import pandas as pd

# eq 7a-e: (constant, linear, quadratic)
E_COEFFS = {
    'H': (-25.475, 0.14537, -0.00020059),   # hydrophobic
    'A': (-26.189, 0.15034, -0.00020920),   # aromatic
    'O': (2.4580, -0.014330, 0.000020374),  # other
    'P': (11.795, -0.067679, 0.000094114),  # polar  (linear term negative)
    'C': (9.6614, -0.054260, 0.000073126),  # charged
}

# Table 1
AA_TYPE = {
    'ALA': 'H', 'ILE': 'H', 'LEU': 'H', 'MET': 'H', 'VAL': 'H',
    'HIS': 'A', 'PHE': 'A', 'TRP': 'A', 'TYR': 'A',
    'CYS': 'O', 'GLY': 'O', 'PRO': 'O',
    'ASN': 'P', 'GLN': 'P', 'SER': 'P', 'THR': 'P',
    'ARG': 'C', 'ASP': 'C', 'GLU': 'C', 'LYS': 'C',
}

T_REF = 296.7      # K, Table 2, 3-parameter model
T_VALID = (250.0, 500.0)

# Kapcha-Rossky scale as published; cross-checked against openabc's CSV below.
KR_LAMBDA = dict(
    ALA=0.730, ARG=0.000, ASN=0.432, ASP=0.378, CYS=0.595,
    GLN=0.514, GLU=0.459, GLY=0.649, HIS=0.514, ILE=0.973,
    LEU=0.973, LYS=0.514, MET=0.838, PHE=1.000, PRO=1.000,
    SER=0.595, THR=0.676, TRP=0.946, TYR=0.865, VAL=0.892,
)


def E(aa_type, T):
    """Type-specific correction to lambda at temperature T (K)."""
    c0, c1, c2 = E_COEFFS[aa_type]
    return c0 + c1 * T + c2 * T ** 2


def kr_maps():
    """(amino acid order, lambda diagonal, sigma matrix) from openabc's KR CSV.

    Read from the installed package rather than retyped, and validated against
    the published KR scale so a parameter-file change cannot pass silently.
    """
    import inspect

    import openabc.forcefields.parameters as P
    from openabc.lib import _amino_acids

    csv = os.path.join(os.path.dirname(inspect.getfile(P)), 'HPS_KR_parameters.csv')
    df = pd.read_csv(csv)
    n = len(_amino_acids)
    lam = np.zeros((n, n))
    sig = np.zeros((n, n))
    for _, r in df.iterrows():
        i = _amino_acids.index(r['atom_type1'])
        j = _amino_acids.index(r['atom_type2'])
        lam[i, j] = lam[j, i] = r['lambda']
        sig[i, j] = sig[j, i] = r['sigma']

    diag = np.diag(lam).copy()
    mixed = 0.5 * (diag[:, None] + diag[None, :])
    if np.abs(lam - mixed).max() > 1e-9:
        raise SystemExit('KR lambda map is not an arithmetic mean of diagonals')
    published = np.array([KR_LAMBDA[a] for a in _amino_acids])
    if np.abs(diag - published).max() > 1e-6:
        raise SystemExit('openabc KR lambda differs from the published scale')
    return list(_amino_acids), diag, sig


def lambda_at(T, amino_acids=None, kr_diag=None):
    """Per-residue lambda_i(T). Returns (amino acid order, lambda vector)."""
    if amino_acids is None or kr_diag is None:
        amino_acids, kr_diag, _ = kr_maps()
    shift = np.array([E(AA_TYPE[a], T) for a in amino_acids])
    return amino_acids, kr_diag + shift


def lambda_map_at(T):
    """20x20 lambda_ij(T) = (lambda_i + lambda_j)/2, matching openabc's mixing."""
    aas, kr_diag, _ = kr_maps()
    _, lam_i = lambda_at(T, aas, kr_diag)
    return 0.5 * (lam_i[:, None] + lam_i[None, :])


def sigma_map():
    """20x20 sigma_ij, temperature independent."""
    return kr_maps()[2]


def main():
    aas, kr_diag, sig = kr_maps()
    print('openabc KR scale matches the published Kapcha-Rossky values')
    print(f'sigma is temperature independent; Ashbaugh-Hatch cutoff '
          f'= 4*max(sigma) = {4 * sig.max():.3f} nm\n')

    print(f'corrections at T_ref = {T_REF} K (must all be ~0):')
    for t in 'HAOPC':
        print(f'  {t}  {E(t, T_REF):+.5f}')
    worst = max(abs(E(t, T_REF)) for t in 'HAOPC')
    if worst > 5e-3:
        raise SystemExit(f'corrections do not vanish at T_ref (max {worst:.4f})')
    print(f'  max |E| = {worst:.5f}  OK\n')

    lam_ref = lambda_map_at(T_REF)
    kr_map = 0.5 * (kr_diag[:, None] + kr_diag[None, :])
    print(f'max |lambda_ij(T_ref) - lambda_ij(KR)| = '
          f'{np.abs(lam_ref - kr_map).max():.6f}  (HPS-T reduces to HPS)\n')

    temps = [250, 280, 296.7, 310, 350, 400]
    print('lambda_i(T) for the residues present in TAU5*:')
    seq_aas = ['ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS',
               'ILE', 'LEU', 'LYS', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR']
    print('  res  type    KR  ' + ''.join(f'{t:>8}' for t in temps))
    for a in seq_aas:
        row = [KR_LAMBDA[a] + E(AA_TYPE[a], t) for t in temps]
        print(f'  {a}   {AA_TYPE[a]}    {KR_LAMBDA[a]:.3f}  '
              + ''.join(f'{v:8.3f}' for v in row))

    print('\nlambda range across all 20 residues:')
    for t in temps:
        _, lam = lambda_at(t, aas, kr_diag)
        flag = '' if T_VALID[0] <= t <= T_VALID[1] else '   [outside fit range]'
        print(f'  {t:6.1f} K   min {lam.min():+.3f}   max {lam.max():+.3f}{flag}')
    print('\nlambda outside [0, 1] is expected: the model does not clamp it.')


if __name__ == '__main__':
    main()
