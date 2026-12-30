"""Signed weights for channel programming by port selection.

Run with Python 3 and NumPy. Three ways to cancel the noise term of standard
PBT are compared for qubits:
  W_port    standard PBT and symmetric exact exclusion (Theorem on the
            optimal signed weight),
  W_inv     the inverse depolarizing map used in the virtual programming
            construction cited in the text,
  W_random  standard PBT and a uniformly random port, which has entanglement
            fidelity 1/d^2 and leaves every pair untouched.
The closed formula for the qubit PBT fidelity is compared with a dense pretty
good measurement for small N.
"""
from math import comb, sqrt

import numpy as np


def pgm_fidelity(n):
    return sum(((n-2*k-1)/sqrt(k+1) + (n-2*k+1)/sqrt(n-k+1))**2 * comb(n, k)
               for k in range(n+1)) / 2**(n+3)


def dense_pgm_fidelity(n, d):
    size = d**(n+1)
    phi = np.eye(d).reshape(-1)/sqrt(d)
    signals = []
    for k in range(n):
        # Registers A_0,...,A_{n-1},C.
        P = np.kron(np.outer(phi, phi), np.eye(d**(n-1)))
        order = [k, n] + [j for j in range(n) if j != k]
        axes = [order.index(j) for j in range(n+1)]
        P = P.reshape([d]*(2*n+2)).transpose(axes + [a+n+1 for a in axes])
        signals.append(P.reshape(size, size))
    vals, V = np.linalg.eigh(sum(signals))
    keep = vals > 1e-10
    B = (V[:, keep]/np.sqrt(vals[keep])) @ V[:, keep].T
    # Normalized signals are the projectors divided by d^(n-1).
    return sum(np.trace(B @ S @ B @ S) for S in signals)/d**(n+1)


def check_weight_gap(F, d, n):
    for f in (1/d**2, d**(-n-1)):
        assert 0 < f < F
        w_plus, w_minus = (1-f)/(F-f), -(1-F)/(F-f)
        np.testing.assert_allclose(w_plus+w_minus, 1.)
        np.testing.assert_allclose(w_plus*F+w_minus*f, 1.)
        gap = w_plus - w_minus - (2/F-1)
        np.testing.assert_allclose(gap, 2*f*(1-F)/(F*(F-f)), atol=1e-13)


def weights(F, d):
    f = 1/d**2
    port = 2/F - 1
    inverse = 1 + 2*(1-f)*(1-F)/(F-f)
    random = (2-F-f)/(F-f)
    return port, inverse, random


if __name__ == '__main__':
    for n in (2, 3, 4, 5):
        np.testing.assert_allclose(dense_pgm_fidelity(n, 2), pgm_fidelity(n), atol=1e-10)
    print('N   F_e        W_port   W_inv    W_random  (W_random-1)/(W_port-1)')
    for n in range(3, 11):
        F = pgm_fidelity(n)
        port, inverse, random = weights(F, 2)
        check_weight_gap(F, 2, n)
        # Differences quoted in the text.
        np.testing.assert_allclose(inverse - port, 2*(1-F)**2/(4*F*(F-0.25)), atol=1e-12)
        np.testing.assert_allclose(random - port, 2*(1-F)/(4*F*(F-0.25)), atol=1e-12)
        np.testing.assert_allclose((random-1)/(port-1), F/(F-0.25), atol=1e-12)
        assert port < inverse < random
        print(f'{n:<3d} {F:.6f}   {port:.4f}   {inverse:.4f}   {random:.4f}    {(random-1)/(port-1):.4f}')
    for n, d in [(3, 3), (4, 3)]:
        F = dense_pgm_fidelity(n, d)
        check_weight_gap(F, d, n)
        port, inverse, random = weights(F, d)
        print(f'N={n} d={d}  F_e={F:.6f}  W_port={port:.4f}  W_inv={inverse:.4f}  W_random={random:.4f}')
    print('Programming weights: W_port < W_inv < W_random and the quoted differences passed.')
