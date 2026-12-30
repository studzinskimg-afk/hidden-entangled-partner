"""Test two successive measurements for the five-port symmetric qubit family.

Run with Python 3 and NumPy alongside check_qubit.py and check_reuse.py.
Ports are numbered from zero. Each test uses all first outcomes and every
choice of three surviving ports for the second measurement.
"""
from itertools import combinations
from math import sqrt

import numpy as np

from check_qubit import evaluate
from check_reuse import bell_columns, embed, root, same, seed


def first_effect(b1):
    """Couple the four spectator spins to the triplet on port 0 and C."""
    eye = np.eye(64)

    def swap(i, j):
        return eye.reshape([2] * 6 + [64]).swapaxes(i, j).reshape(64, 64)

    def spin_sectors(sites):
        m = len(sites)
        j2 = m * (4 - m) * eye / 4 + sum(swap(*ij) for ij in combinations(sites, 2))
        values, vectors = np.linalg.eigh(j2)
        return [vectors[:, np.isclose(values, j * (j + 1))] for j in range(m // 2 + 1)]

    # In the singlet frame the allowed pair subspace is the triplet.
    triplet = (eye + swap(0, 5)) / 2
    total = spin_sectors(range(6))
    spectators = spin_sectors(range(1, 5))
    a, b, c = evaluate(5, 'uniform', return_coefficients=True)
    a[2], b[1], c[0] = 0.5 - b1, b1, 0.8 - b1
    G = np.zeros_like(eye)
    for coeffs, shift in ((a, 1), (b, 0), (c, -1)):
        for r, weight in coeffs.items():
            j = 2 - r
            U, V = spectators[j], total[j + shift]
            G += weight * (U @ U.T) @ (V @ V.T) @ triplet
    # Return to the canonical Bell basis on C.
    rotation = np.kron(np.eye(32), [[0, -1], [1, 0]])
    return rotation.T @ G @ rotation


def second_measurements():
    """The four triple choices, in the local order of the surviving ports."""
    local = seed(2)
    for triple in combinations(range(4), 3):
        effects = {}
        for j in triple:
            sites = [j] + [k for k in triple if k != j] + [4]
            M = embed(local, sites, 5, 2)
            assert np.linalg.eigvalsh(M).min() > -2e-11
            same(M @ bell_columns(2, 4, j), 0)
            effects[j] = M
        same(sum(effects.values()), np.eye(32))
        yield effects


def check(b1, measurements):
    G = first_effect(b1)
    indices = np.arange(64).reshape([2] * 6)
    perms = [indices.swapaxes(0, i).ravel() for i in range(5)]
    effects = [G[np.ix_(p, p)] for p in perms]
    same(sum(effects), np.eye(64))
    results = []
    for i, effect in enumerate(effects):
        same(effect @ bell_columns(2, 5, i), 0)
        H = root(effect)
        # Normalized branch in order A_0,...,A_4,C_1,B_0,...,B_4,R_1.
        psi = H.reshape([2] * 12) * sqrt(5 / 64)
        same(np.linalg.norm(psi), 1)
        surviving = [j for j in range(5) if j != i]
        order = surviving + [6 + j for j in surviving] + [i, 5, 6 + i, 11]
        pairs = psi.transpose(order).reshape(16, 16, -1)
        F = np.linalg.norm(pairs.trace(axis1=0, axis2=1) / 4)**2
        same(F, 5 * np.trace(H)**2 / (3 * 4**5))

        # Trace out all but the surviving A registers and one B_j. The
        # column with R_1=1 and every other traced bit zero is common to all j.
        w = np.eye(32)[:, 1]
        c = H[0, 2**(5 - surviving[0]) + 1]
        weight = 5 * c**2 / 64
        assert weight > 1e-10
        theta = []
        for j in surviving:
            keep = surviving + [6 + j]
            discard = [k for k in range(12) if k not in keep]
            P = psi.transpose(keep + discard).reshape(32, -1)
            same(P[:, 1], sqrt(5 / 64) * c * w)
            rho = P @ P.T
            same(np.trace(rho), 1)
            assert np.linalg.eigvalsh(rho - weight * np.outer(w, w)).min() > -2e-11
            theta.append(rho)

        for M in measurements:
            f2 = sum(np.trace(M[j] @ theta[j]) for j in M) / 4
            assert 0 < weight / 4 - 2e-11 <= f2 <= 1 - F + 2e-11
            results.append((F, weight, f2))
    same(results, [results[0]] * len(results))
    return results[0]


if __name__ == '__main__':
    measurements = list(second_measurements())
    reference = {evaluate(5, mode, True)[1][1]: mode for mode in ('uniform', 'opt')}
    print('N=5 d=2  b1           common weight     second overlap    joint loss')
    for b1 in sorted(set(np.linspace(0, 0.5, 11)) | set(reference)):
        fidelity, weight, f2 = check(b1, measurements)
        if b1 in reference:
            same(fidelity, evaluate(5, reference[b1]))
        print(f'         {b1:.9f}  {weight:.9e}   {f2:.9e}   {1-fidelity:.9e}  passed')
