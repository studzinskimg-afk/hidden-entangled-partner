"""Test the forgotten-triple obstruction by tracing out the other registers.

Construct three-qubit-port effects directly from the triplet projectors.
For each sampled branch, vectorize its Kraus operator on all Bell pairs.
Form the conditional states by summing density matrices, never amplitudes.
Only NumPy and Python 3 are required. Port numbers start at zero.
"""
from itertools import combinations
from math import comb, sqrt

import numpy as np


def triple_root():
    # The first port is selected. Register order is A0,A1,A2,C1.
    eye = np.eye(16)
    def triplet(a, b):
        return (eye + eye.reshape(2, 2, 2, 2, 16).swapaxes(a, b).reshape(16, 16))/2
    gamma = [triplet(i, 3) @ triplet((i+1) % 3, (i+2) % 3) for i in range(3)]
    T = np.kron(np.eye(8), [[0, -1], [1, 0]])
    G = [T.T @ np.linalg.solve(sum(gamma), g) @ T for g in gamma]
    np.testing.assert_allclose(sum(G), eye, atol=1e-13)
    val, U = np.linalg.eigh(G[0])
    H = (U * np.sqrt(np.where(val > 1e-12, val, 0))) @ U.T
    np.testing.assert_allclose(H @ H, G[0], atol=1e-13)
    return H


def check(N):
    H = triple_root()
    # Matrix element <0011|H|0000> on the triple, with port 2 a spectator.
    c3 = 3 * abs(H[3, 0])**2 / 16
    assert c3 > 0
    common = c3 * (2/(N-1)) * 2.**(3-N)
    # |0...0> on retained Alice qubits, |1> on the second input.
    witness = np.zeros((2**N, 2**N))
    witness[1, 1] = common
    # Stronger lower bound using the triplet on the two affected ports.
    n = N - 1
    f = 7/16 + 5*sqrt(3)/64 + sqrt(6)/16
    a_min = (1 - 4*f/3)/4
    overlap = 2*a_min*(n-2)/(n*(n-1))
    floor = overlap * 4 / 2**N
    assert a_min > 0
    for i in range(N):
        ports = [j for j in range(N) if j != i]
        theta = {j: np.zeros_like(witness) for j in ports}
        p_i = 0.
        for a, b in combinations(ports, 2):
            order = [i, a, b, N] + [k for k in ports if k not in (a, b)]
            K = np.kron(H, np.eye(2**(N-3))) / sqrt(comb(N, 3))
            # Axis labels 0,...,N on Alice, N+1,...,2N+1 on Bob and R1.
            labels = order + [x + N+1 for x in order]
            state = K.reshape([2]*(2*N+2)) / sqrt(2**(N+1))
            p_i += np.sum(state**2)
            for j in ports:
                keep = ports + [j + N+1]
                axes = [labels.index(x) for x in keep]
                axes += [x for x in range(2*N+2) if x not in axes]
                psi = state.transpose(axes).reshape(2**N, -1)
                theta[j] += psi @ psi.T
        np.testing.assert_allclose(p_i, 1/N)
        for rho in theta.values():
            rho /= p_i
            np.testing.assert_allclose(rho.trace(), 1.)
            assert np.linalg.eigvalsh(rho - witness)[0] >= -2e-13
            if n >= 3:
                assert np.linalg.eigvalsh(rho)[0] >= floor - 2e-13
    print(f'N={N} ordered pairs={N*(N-1)} common weight >= {common:.9g}'
          f'  eigenvalue lower bound = {floor:.9g} passed')


if __name__ == '__main__':
    for N in range(3, 8):
        check(N)
