"""Standard PBT on the retained qubit pairs after an exact exclusion round.

Run with Python 3 and NumPy alongside check_qubit.py and check_reuse.py.

First round: N maximally entangled qubit pairs and either
  * the Lueders instrument of a symmetric exact POVM, with the coefficients of
    check_qubit ('uniform' is the average over triples, 'opt' maximizes the
    joint fidelity), or
  * the three port measurement on a fixed triple containing the outcome.
Second round: a fresh input and the pretty good measurement for N-1 ideal
pairs, applied to the N-1 retained pairs. Bob selects the announced port.

The entanglement fidelity of the second round is computed in two ways. The
dense route builds all operators in the computational basis. The spin route
uses the permutation symmetry of the N-2 ports that are neither selected in
the first round nor tested in the second. Their total spin s is conserved, so
all operators act on a spin s coupled to four qubits, and commute with the
total z component. Numerical checks are not proofs.
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb, sqrt

import numpy as np

from check_qubit import evaluate
from check_reuse import embed, root, same, seed


def pgm_fidelity(n):
    """Qubit PBT entanglement fidelity for n maximally entangled pairs."""
    return sum(((n-2*k-1)/sqrt(k+1) + (n-2*k+1)/sqrt(n-k+1))**2 * comb(n, k)
               for k in range(n+1)) / 2**(n+3)


# ---------------------------------------------------------------- spin route
def sector(s, m):
    """Spin s and qubits (A_i, A_j, C_1, C_2) at total z component m."""
    basis = []
    for bits in product((0, 1), repeat=4):
        shifted = m - sum(0.5 - b for b in bits) + s
        if -1e-9 <= shifted <= 2*s + 1e-9 and abs(shifted - round(shifted)) < 1e-9:
            basis.append((round(shifted), bits))
    index = {b: i for i, b in enumerate(basis)}
    size = len(basis)

    def bulk(k):
        """S . s_k for the collective spin and qubit k."""
        M = np.zeros((size, size))
        for (q, bits), a in index.items():
            mu = q - s
            M[a, a] += mu * (0.5 - bits[k])
            if bits[k] == 0:
                flipped = list(bits)
                flipped[k] = 1
                target = index.get((q + 1, tuple(flipped)))
                if target is not None:
                    c = 0.5 * sqrt(s*(s+1) - mu*(mu+1))
                    M[target, a] += c
                    M[a, target] += c
        return M

    def pair(k, l):
        """s_k . s_l = (swap - 1/2)/2."""
        M = np.zeros((size, size))
        for (q, bits), a in index.items():
            swapped = list(bits)
            swapped[k], swapped[l] = swapped[l], swapped[k]
            M[index[q, tuple(swapped)], a] += 0.5
        return M - 0.25*np.eye(size)

    return size, bulk, pair


def second_round(N, mode, all_m=False, split=False):
    """Second round fidelity after the Lueders instrument of evaluate(N, mode).

    When split is set, also return the two terms of the gain identity in Appendix E.
    mode None means that no first measurement is made. Both C registers are
    in the singlet frame, so every signal projector is a singlet projector.
    """
    abc = evaluate(N, mode, return_coefficients=True) if mode else None
    spin = lambda x: (np.sqrt(1 + 4*np.maximum(x, 0)) - 1)/2
    total = np.zeros(3) if split else 0.
    for r in range((N-2)//2 + 1):
        s = (N-2)/2 - r
        multiplicity = comb(N-2, r) - (comb(N-2, r-1) if r else 0)
        ms = [s + 2 - k for k in range(round(2*s + 4) + 1)]
        # The trace is invariant under rotations and the total spin is at
        # least s-2, so the sector traces agree for all |m| <= s-2.
        low = max(s - 2, 0)
        traces = {}
        for m in (ms if all_m else [m for m in ms if m >= low - 1e-9]):
            size, bulk, pair = sector(s, m)
            if not size:
                traces[m] = 0.
                continue
            I = np.eye(size)
            Si, Sj, S1, S2 = (bulk(k) for k in range(4))
            if abc is None:
                H = I/sqrt(N)
            else:
                # Spectators: collective spin and A_j. Pair: A_i and C_1.
                R2 = (s*(s+1) + 0.75)*I + 2*Sj
                L2 = 1.5*I + 2*pair(0, 2)
                J2 = (s*(s+1) + 2.25)*I + 2*(Si + Sj + S1 + pair(0, 1)
                                             + pair(1, 2) + pair(0, 2))
                _, U = np.linalg.eigh(J2 + sqrt(2)*R2 + sqrt(3)*L2)
                J, j, L = [spin((U.T @ X @ U).diagonal()) for X in (J2, R2, L2)]
                weights = [abc[round(1 - (a - b))].get(round((N-1)/2 - b), 0.)
                           if c > 0.5 else 0. for a, b, c in zip(J, j, L)]
                H = (U*np.sqrt(np.maximum(weights, 0))) @ U.T
            # Sum over the retained ports of the singlet projector with C_2.
            Sigma = (N-1)/4*I - (S2 + pair(1, 3))
            vals, V = np.linalg.eigh(Sigma)
            keep = vals > 1e-9
            inverse_root = (V[:, keep]/np.sqrt(vals[keep])) @ V[:, keep].T
            kernel = V[:, ~keep] @ V[:, ~keep].T
            signal = 0.25*I - pair(1, 3)
            M = inverse_root @ signal @ inverse_root + kernel/(N-1)
            value = np.trace(M @ H @ signal @ H)
            if split:
                # The full trace is normalized below. Subtract the fresh
                # reference on all sectors, including the first singlet.
                change = np.trace(M @ (H @ H - I/N) @ signal)
                comm = 0.5*np.trace((H @ M - M @ H) @ (H @ signal - signal @ H))
                traces[m] = np.array([value, change, comm])
            else:
                traces[m] = value
        if all_m:
            block = sum(traces.values())
        else:
            block = sum(traces[min(traces, key=lambda x: abs(x - max(abs(m), low)))]
                        for m in ms)
        total += float(Fraction(multiplicity, 2**(N+2))) * block
    if split:
        return N*(N-1)*total
    return float(N*(N-1)*total)


# --------------------------------------------------------------- dense route
def reduced_signal(H, N, i, j):
    """State of the retained ports and B_j (as C_2) after Kraus operator H.

    H acts on A_0,...,A_{N-1},C_1. The result is ordered as the retained
    ports followed by C_2 and is normalized.
    """
    q = N + 1
    T = H.reshape([2]*(2*q))
    retained = [k for k in range(N) if k != i]
    L = 2**(N-1)
    theta = np.zeros((L, 2, L, 2))
    for a in range(2):
        left = np.take(T, a, axis=q + j).reshape(2**q, 2**N)
        for b in range(2):
            right = np.take(T, b, axis=j).reshape(2**N, 2**q)
            X = (left @ right).reshape([2]*(2*q))
            X = np.trace(X, axis1=N, axis2=2*N + 1)          # C_1
            X = np.trace(X, axis1=i, axis2=N + i)            # A_i
            theta[:, a, :, b] = X.reshape(L, L)
    theta = theta.reshape(2*L, 2*L)
    return theta/np.trace(theta)


def pgm_effects(n):
    """Pretty good measurement for n ideal pairs, registers A_0..A_{n-1}, C."""
    bell = np.eye(2).reshape(-1, 1)/sqrt(2)
    signals = [embed(bell @ bell.T, (k, n), n + 1, 2) for k in range(n)]
    vals, V = np.linalg.eigh(sum(signals))
    keep = vals > 1e-10
    B = (V[:, keep]/np.sqrt(vals[keep])) @ V[:, keep].T
    kernel = np.eye(2**(n+1)) - V[:, keep] @ V[:, keep].T
    return [B @ S @ B + kernel/n for S in signals]


def dense(N, sampled=False):
    """Dense second round fidelity for first outcome N-1."""
    local = seed(2)
    i = N - 1
    if sampled:
        G = embed(local, (i, N-3, N-2, N), N + 1, 2)
    else:
        G = sum(embed(local, (i, j, k, N), N + 1, 2)
                for j, k in combinations(range(N-1), 2))/comb(N, 3)
    H = root(G)
    M = pgm_effects(N-1)
    if sampled:
        # N-3 untouched retained ports are equivalent. The two touched ones
        # are treated separately.
        ports = [(0, N-3), (N-3, 1), (N-2, 1)]
    else:
        ports = [(0, N-1)]
    return sum(w*np.trace(M[j] @ reduced_signal(H, N, i, j)) for j, w in ports)/4


if __name__ == '__main__':
    # No first measurement reproduces the closed formula for N-1 ports.
    for N in (4, 5, 8, 13, 40):
        same(second_round(N, None, all_m=N < 20), pgm_fidelity(N-1))
    # Dense and spin routes agree for the average over triples.
    for N in range(4, 9):
        value = dense(N)
        same(second_round(N, 'uniform', all_m=True), value)
        same(second_round(N, 'uniform'), value)
    for N in (9, 12):
        for mode in ('uniform', 'opt'):
            np.testing.assert_allclose(second_round(N, mode, all_m=True),
                                       second_round(N, mode), atol=1e-11, rtol=0)

    print('N    fresh N-1    global avg   global opt   fresh N-3    sampled, all retained')
    table = {}
    for N in list(range(5, 41)) + [50, 60, 80, 100, 150, 200, 300, 400]:
        fresh, fewer = pgm_fidelity(N-1), pgm_fidelity(N-3)
        average, optimum = second_round(N, 'uniform'), second_round(N, 'opt')
        table[N] = fresh, average, optimum, fewer
        # The global measurements beat discarding the two touched pairs.
        assert min(average, optimum) > fewer
        assert (average >= fresh) == (N >= 10)
        if N in (5, 6, 7, 8, 9, 10, 20, 50, 100):
            last = f'{dense(N, sampled=True):.6f}' if N <= 10 else '   -'
            print(f'{N:<4d} {fresh:.6f}     {average:.6f}     {optimum:.6f}     '
                  f'{fewer:.6f}     {last}')
    print('N    N^2 [F2(avg) - F(N-1)]   N^2 [F2(opt) - F(N-1)]   N^2 [F(N-1) - F(N-3)]')
    for N in (50, 100, 200, 400):
        fresh, average, optimum, fewer = table[N]
        print(f'{N:<4d} {N*N*(average-fresh):.4f}                   '
              f'{N*N*(optimum-fresh):.4f}                   {N*N*(fresh-fewer):.4f}')
    fresh, average, optimum, fewer = table[400]
    assert abs(400**2*(average - fresh) - 3/8) < 2e-3
    assert abs(400**2*(optimum - fresh) - 3/8) < 2e-3
    assert abs(400**2*(fresh - fewer) - 3/2) < 2e-2
    print('Dense and spin routes agree for N=4..8.')
    print('N, mode, n^2 times the marginal and commutator terms (n=N-1)')
    for N in (5, 6, 10, 50, 100, 200, 400):
        for mode in ('uniform', 'opt'):
            fidelity, change, commutator = second_round(N, mode, split=True)
            same(fidelity - pgm_fidelity(N-1), change + commutator)
            change *= (N-1)**2
            commutator *= (N-1)**2
            print(N, mode, f'{change:.8f}', f'{commutator:.8f}')
            if N == 400:
                assert abs(change - 0.5) < 0.002
                assert abs(commutator + 0.125) < 0.001
