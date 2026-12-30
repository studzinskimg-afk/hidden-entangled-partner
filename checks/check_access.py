"""Verify the subset construction (keeping the POVM fixed) by averaging embedded effects.

The calculation below uses the first outcome by permutation covariance.
For all nonzero contributions we also contract the square root against the
retained Bell pairs to compute the fidelity, without using the asymptotics.
"""
from itertools import combinations
from math import comb

import numpy as np

from check_qubit import evaluate
from check_reuse import embed, root, same, seed


def check(N, d):
    F = seed(d)
    all_sites = range(N)
    triples = {
        frozenset((0, a, b)): embed(F, (0, a, b, N), N+1, d)
        for a, b in combinations(range(1, N), 2)
    }
    original = sum(triples.values())/comb(N, 3)
    L = d**(N-1)
    for m in range(3, N+1):
        weight = 1/comb(N, m)
        total = np.zeros_like(original)
        fidelity = 0.
        for D in combinations(all_sites, m):
            if 0 not in D:
                continue
            effect = sum(G for T, G in triples.items() if T.issubset(D))/comb(m, 3)
            total += weight * effect
            # A1, A2...AN, C. Trace A2...AN to contract the retained pairs.
            partial = root(effect).reshape(d, L, d, d, L, d).trace(axis1=1, axis2=4)
            fidelity += weight*N*np.linalg.norm(partial)**2 / (d*L)**2
        same(total, original)
        if d == 2:
            same(fidelity, evaluate(m, 'uniform'))
            assert fidelity <= evaluate(m, 'opt') + 1e-12
        print(f'N={N} d={d} m={m}  same POVM, joint infidelity {1-fidelity:.10f}')


if __name__ == '__main__':
    for N in range(3, 301):
        for m in range(3, N+1):
            assert comb(N-3,m-3)*comb(N,3)==comb(N,m)*comb(m,3)
    for N, d in [(3, 2), (4, 2), (5, 2), (6, 2), (4, 3)]:
        check(N, d)
    assert next(m for m in range(3,101) if 1-evaluate(m,'uniform') < .01)==15
    print('Fixed POVM panel: first crossing at m=15 and combinatorial weights through N=300 passed.')
