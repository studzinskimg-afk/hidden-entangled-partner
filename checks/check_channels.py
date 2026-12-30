"""Dense qubit checks for the setup, the joint fidelity, the qubit classification
and the programming weights. The capped measurement belongs to the note on
information and predictability. Run from the project root.

The average over triples uses physical swap matrices independently of the
spin coefficients. The optimal and capped measurements use the scalar roots
from check_qubit, but their completeness, survival and Choi matrices are
recomputed in the computational basis. Numerical checks are not proofs.
"""
from itertools import combinations
from math import comb, sqrt

import numpy as np
from check_qubit import evaluate


def same(a, b):
    np.testing.assert_allclose(a, b, atol=2e-8, rtol=0)


def check(n):
    q, L = n+1, 2**(n-1)
    I = np.eye(2**q)
    # Tensor order C, A1, ..., An, with C in the singlet frame.
    def swap(i, j):
        return I.reshape([2]*q+[-1]).swapaxes(i, j).reshape(I.shape)

    swaps = {(i, j): swap(i, j) for i, j in combinations(range(q), 2)}
    triplet = {ij: (I+F)/2 for ij, F in swaps.items()}
    shift = [I] + [swaps[1, j] for j in range(2, q)]
    signals = [I-triplet[0, j] for j in range(1, q)]
    phi = (np.eye(4)-swap_pair())/2

    def marginal(K):
        return K.reshape(4, L, 4, L).trace(axis1=1, axis2=3)

    def choi(G):
        same(sum(V @ G @ V for V in shift), I)
        J = n*marginal(G.T)/(4*L)
        f = np.trace(phi @ J)
        same(J, f*phi + (1-f)*(np.eye(4)-phi)/3)
        return J, f

    def survival(G):
        vals, vecs = np.linalg.eigh((G+G.T)/2)
        assert vals.min() > -1e-10
        root = (vecs*np.sqrt(np.where(vals > 1e-11, vals, 0))) @ vecs.T
        return n*np.linalg.norm(marginal(root))**2/(4*L**2)

    vals, vecs = np.linalg.eigh(sum(signals))
    mask = vals > 1e-10
    U = vecs[:, mask]
    B = (U/np.sqrt(vals[mask])) @ U.T
    pgm = B @ signals[0] @ B + (I-U @ U.T)/n
    plus, fp = choi(pgm)
    if n == 2:
        minus, fm = choi(I-pgm)
        same(fm, (1-np.sqrt(3)/2)/4)
    else:
        sampled = 0.
        uniform = np.zeros_like(I)
        count = comb(n, 3)
        for j, k in combinations(range(2, q), 2):
            R = triplet[0, 1] @ triplet[j, k]
            A = R + triplet[0, j] @ triplet[1, k] + triplet[0, k] @ triplet[1, j]
            H = np.linalg.solve(A, R)
            sampled += survival(H)/count
            uniform += H/count
        same(sampled, evaluate(3, 'uniform'))
        minus, fm = choi(uniform)
        same(fm, 0)

        def spin2(indices):
            m = len(indices)
            return m*(4-m)*I/4 + sum(swaps[i, j] for i, j in combinations(indices, 2))

        total, rest, T = spin2(range(q)), spin2(range(2, q)), triplet[0, 1]
        _, U = np.linalg.eigh(total + sqrt(2)*rest + sqrt(3)*T)
        J, j, h = [(U.T @ M @ U).diagonal() for M in (total, rest, T)]
        spin = lambda x: (np.sqrt(1+4*x)-1)/2
        r = np.rint((n-1)/2-spin(j)).astype(int)
        branch = np.rint(1-spin(J)+spin(j)).astype(int)
        for mode in ('uniform', 'opt', 'capped'):
            abc = evaluate(n, mode, return_coefficients=True)
            weights = [abc[b][k] if z > .5 else 0 for k, b, z in zip(r, branch, h)]
            G = (U*weights) @ U.T
            same(G @ signals[0], 0)
            same(choi(G)[0], minus)
            if mode == 'uniform':
                same(G, uniform)
            if mode == 'capped':
                same(max(weights), 2/(n-1))
            same(survival(G), evaluate(n, mode))

    a = (1-fm)/(fp-fm)
    same(a*plus+(1-a)*minus, phi)
    same(2*a-1, 2*np.sqrt(3) if n == 2 else 2/fp-1)
    print(f'N={n}  F-={fm:.9f}  F+={fp:.9f}  W={2*a-1:.9f}  passed')


def swap_pair():
    return np.eye(4).reshape(2, 2, 4).swapaxes(0, 1).reshape(4, 4)


if __name__ == '__main__':
    for ports in range(2, 7):
        check(ports)
