"""Checks for the lemma that two ports never suffice and for the appendix on
local exclusion protocols.

Run with Python 3 and NumPy. Rational identities use exact fractions.
Port and symbol labels start at zero, as in that appendix.

 1. The matrix element used in the two port lemma.
 2. The twirling lemma: permutation moments of the port operators used for
    one-way exclusion from A to C, and a direct twirl for four qubit ports.
 3. The matrix M of the two-way qutrit protocol and its refinements.
 4. The witness W that excludes separable measurements for three qubit ports.
 5. The partial transpose on C of the three qubit port effects.
 6. The symmetric subspace count behind the one-way obstruction, and the
    trine example.
Numerical checks are not proofs.
"""
from fractions import Fraction as Fr
from itertools import combinations, permutations, product
from math import comb, factorial, sqrt

import numpy as np


def cycles(perm):
    seen, count = set(), 0
    for start in range(len(perm)):
        if start not in seen:
            count += 1
            while start not in seen:
                seen.add(start)
                start = perm[start]
    return count


# ------------------------------------------------------------ 1. two ports
def check_two_port_identity(d, rng):
    """<v_y|(M (x) 1)|u_x> = <y,x|M|Phi>/sqrt(d), registers A_1, C, A_j."""
    phi = np.eye(d).reshape(-1)/sqrt(d)                      # on (A_1, C)
    M = rng.normal(size=(d*d, d*d)) + 1j*rng.normal(size=(d*d, d*d))
    big = np.kron(M, np.eye(d))                              # (A_1, C, A_j)
    for x, y in product(range(d), repeat=2):
        u = np.kron(phi, np.eye(d)[x])
        v = np.zeros(d**3)
        for a in range(d):                                   # A_1=y, C=a, A_j=a
            v[(y*d + a)*d + a] = 1/sqrt(d)
        left = v @ big @ u
        right = (M @ phi)[y*d + x]/sqrt(d)
        assert abs(left - right) < 1e-12


# ------------------------------------------------------- 2. twirling lemma
def moment(words, perm):
    """<V_pi> for the uniform superposition of the given words."""
    images = {tuple(w[perm.index(k)] for k in range(len(w))) for w in words}
    return Fr(len(images & set(words)), len(words))


def mixed_moments(vectors, weights, m):
    by_cycles = {}
    for perm in permutations(range(m)):
        value = sum(w*moment(words, perm) for words, w in zip(vectors, weights))
        by_cycles.setdefault(sorted_type(perm), []).append(value)
    return {t: sum(v, Fr(0))/len(v) for t, v in by_cycles.items()}


def sorted_type(perm):
    seen, lengths = set(), []
    for start in range(len(perm)):
        if start not in seen:
            n = 0
            while start not in seen:
                seen.add(start)
                start = perm[start]
                n += 1
            lengths.append(n)
    return tuple(sorted(lengths, reverse=True))


def check_moments():
    rows = []
    # Four qubit ports: weights 3/4 and 1/4.
    vectors = [[(0, 1, 0, 1), (0, 1, 1, 0)], [(0, 1, 0, 0)]]
    weights = [Fr(3, 4), Fr(1, 4)]
    separate = [mixed_moments([v], [Fr(1)], 4) for v in vectors]
    mixed = mixed_moments(vectors, weights, 4)
    for t in sorted(mixed, reverse=True):
        assert mixed[t] == Fr(2)**(len(t) - 4), (t, mixed[t])
        rows.append(('four qubit ports', t, separate[0][t], separate[1][t], mixed[t]))
    # In both vectors the first two ports carry different symbols.
    assert all(w[0] != w[1] for words in vectors for w in words)

    # Three ports with d >= 4: weights 3/d, 2/d^2 and the rest.
    vectors = [[(1, 0, 0)], [(1, 2, 0), (2, 0, 1)], [(1, 2, 0)]]
    separate = [mixed_moments([v], [Fr(1)], 3) for v in vectors]
    for d in range(3, 9):
        weights = [Fr(3, d), Fr(2, d*d), 1 - Fr(3, d) - Fr(2, d*d)]
        assert (min(weights) >= 0) == (d >= 4)
        mixed = mixed_moments(vectors, weights, 3)
        for t, value in mixed.items():
            assert value == Fr(d)**(len(t) - 3), (d, t, value)
    for t in sorted(separate[0], reverse=True):
        rows.append(('three ports', t, *(s[t] for s in separate)))
    # Every word avoids symbol i at port i.
    assert all(w[i] != i for words in vectors for w in words for i in range(3))
    return rows


def check_direct_twirl():
    """Project the four qubit port operator onto the span of permutations."""
    d, m = 2, 4
    size = d**m
    basis = list(product(range(d), repeat=m))
    index = {w: i for i, w in enumerate(basis)}
    perms = list(permutations(range(m)))
    V = []
    for perm in perms:
        P = np.zeros((size, size))
        for w in basis:
            P[index[tuple(w[perm.index(k)] for k in range(m))], index[w]] = 1
        V.append(P)
    M = np.zeros((size, size))
    for words, weight in [([(0, 1, 0, 1), (0, 1, 1, 0)], 0.75), ([(0, 1, 0, 0)], 0.25)]:
        vec = np.zeros(size)
        for w in words:
            vec[index[w]] = 1/sqrt(len(words))
        M += weight*np.outer(vec, vec)
    # Average over port permutations first, as in the protocol.
    M = sum(P @ M @ P.T for P in V)/len(V)
    # The collective twirl is the orthogonal projection onto the commutant.
    gram = np.array([[np.trace(A.T @ B) for B in V] for A in V])
    rhs = np.array([np.trace(A.T @ M) for A in V])
    coeffs = np.linalg.pinv(gram) @ rhs
    twirl = sum(c*P for c, P in zip(coeffs, V))
    np.testing.assert_allclose(twirl, np.eye(size)/size, atol=1e-12)

    # Embedding in coordinate planes for d > 2: diagonal of sum_{a<b} L_ab^{(x)4}/(d-1).
    for d in (3, 4, 5):
        for word in product(range(d), repeat=4):
            planes = sum(set(word) <= {a, b} for a, b in combinations(range(d), 2))
            expected = {1: 1, 2: Fr(1, d-1)}.get(len(set(word)), 0)
            assert Fr(planes, d-1) == expected


# ------------------------------------------------------ 3. qutrit protocol
def check_qutrit():
    words = list(permutations(range(3)))
    entry = {0: Fr(1, 6), 2: Fr(1, 18), 3: Fr(1, 54)}
    M = [[entry[sum(a != b for a, b in zip(x, y))] for y in words] for x in words]

    def refinement(c, j):
        R = [[Fr(0)]*6 for _ in range(6)]
        for a, x in enumerate(words):
            for b, y in enumerate(words):
                if x[j] != c and y[j] != c:
                    R[a][b] = (Fr(1, 12)*Fr(2, 3)**(x.index(c) != y.index(c))
                               * Fr(1, 3)**(x[j] != y[j]))
        return R

    for c in range(3):
        parts = [refinement(c, j) for j in range(3)]
        for a in range(6):
            for b in range(6):
                assert sum(p[a][b] for p in parts) == M[a][b]
        for part in parts:
            assert np.linalg.eigvalsh(np.array(part, dtype=float)).min() > -1e-14
    assert np.linalg.eigvalsh(np.array(M, dtype=float)).min() > 1e-3
    # Permutation moments 1, 1/3, 1/9 of M.
    for perm in permutations(range(3)):
        value = sum(M[words.index(tuple(x[perm.index(k)] for k in range(3)))][a]
                    for a, x in enumerate(words))
        assert value == Fr(3)**(cycles(perm) - 3)


# ---------------------------------------- 4 and 5. three qubit ports, exact
def matmul(A, B):
    return [[sum(a*b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def lin(*terms):
    size = len(terms[0][1])
    return [[sum(c*M[r][s] for c, M in terms) for s in range(size)] for r in range(size)]


def swap(i, j, n=4):
    M = [[Fr(0)]*2**n for _ in range(2**n)]
    for x in range(2**n):
        bits = [(x >> (n-1-k)) & 1 for k in range(n)]
        bits[i], bits[j] = bits[j], bits[i]
        M[sum(b << (n-1-k) for k, b in enumerate(bits))][x] = Fr(1)
    return M


def three_port_effects():
    """Effects in the singlet frame, registers A_1, A_2, A_3, C."""
    I = [[Fr(int(r == s)) for s in range(16)] for r in range(16)]
    F = {p: swap(*p) for p in combinations(range(4), 2)}
    Q = {p: lin((Fr(1, 2), I), (Fr(1, 2), F[p])) for p in F}
    R = [matmul(Q[0, 3], Q[1, 2]), matmul(Q[1, 3], Q[0, 2]), matmul(Q[2, 3], Q[0, 1])]
    X = lin(*[(Fr(1), F[p]) for p in F])                   # total spin squared
    X2 = matmul(X, X)
    A = lin(*[(Fr(1), r) for r in R])
    assert A == lin((Fr(3, 2), I), (Fr(-1, 2), X), (Fr(1, 8), X2))
    inverse = lin((Fr(2, 3), I), (Fr(5, 18), X), (Fr(-1, 18), X2))
    assert matmul(A, inverse) == I
    E = [matmul(inverse, r) for r in R]
    assert lin(*[(Fr(1), e) for e in E]) == I
    P0 = lin((Fr(1), I), (Fr(-2, 3), X), (Fr(1, 12), X2))  # (X-6)(X-2)/12
    assert matmul(P0, P0) == P0 and sum(P0[r][r] for r in range(16)) == 2
    return I, F, E, P0


def trace(M):
    return sum(M[r][r] for r in range(len(M)))


def check_three_qubit_ports():
    I, F, E, P0 = three_port_effects()
    # Witness of the nonseparability proof: W = sum_k F_{C A_k} + 3 P_0 - 2.
    W = lin((Fr(1), F[0, 3]), (Fr(1), F[1, 3]), (Fr(1), F[2, 3]), (Fr(3), P0), (Fr(-2), I))
    assert trace(W) == -2
    # Compression to |00> on (A_1, C) is |00><00| on (A_2, A_3).
    rows = [x for x in range(16) if not (x >> 3) & 1 and not x & 1]
    block = [[W[r][s] for s in rows] for r in rows]
    assert block == [[Fr(int(r == s == 0)) for s in range(4)] for r in range(4)]
    values = [trace(matmul(W, e)) for e in E]
    assert values == [Fr(-2, 3)]*3

    # Back to the Bell frame: conjugate C by U_0 = [[0,-1],[1,0]], then
    # transpose C. Check the spectrum through the minimal polynomial and
    # three traces.
    def to_bell(M):
        out = [[Fr(0)]*16 for _ in range(16)]
        for r in range(16):
            for s in range(16):
                if M[r][s]:
                    # U_0^T |c> : |0> -> -|1>, |1> -> |0>.
                    sr = -1 if r & 1 == 0 else 1
                    ss = -1 if s & 1 == 0 else 1
                    out[r ^ 1][s ^ 1] += sr*ss*M[r][s]
        return out

    def transpose_c(M):
        out = [[Fr(0)]*16 for _ in range(16)]
        for r in range(16):
            for s in range(16):
                out[(r & ~1) | (s & 1)][(s & ~1) | (r & 1)] = M[r][s]
        return out

    spectra = []
    for e in E:
        G = to_bell(e)
        for operator in (G, transpose_c(G)):
            P = operator
            P2 = matmul(P, P)
            P3 = matmul(P2, P)
            P4 = matmul(P3, P)
            # x (x-1) (3x-1) (3x-2) = 9x^4 - 18x^3 + 11x^2 - 2x.
            zero = lin((Fr(9), P4), (Fr(-18), P3), (Fr(11), P2), (Fr(-2), P))
            assert all(v == 0 for row in zero for v in row)
            # Multiplicities of the eigenvalues 1, 1/3, 2/3 from power sums.
            t1, t2, t3 = trace(P), trace(P2), trace(P3)
            assert (t1, t2, t3) == (Fr(16, 3), Fr(4), Fr(94, 27))
            spectra.append((t1, t2, t3))
    assert len(set(spectra)) == 1
    return values[0]


# ------------------------------------------------------- 6. small formulas
def check_small():
    for d in range(2, 9):
        assert (Fr(comb(d+2, 3), d**3) <= Fr(1, 3)) == (d >= 4)
    trine = (1 - sqrt(2/3))/3
    assert trine < 1/12
    return trine


if __name__ == '__main__':
    rng = np.random.default_rng(11)
    for d in (2, 3, 4):
        check_two_port_identity(d, rng)
    print('Two port lemma: matrix element identity passed for d = 2, 3, 4')
    print('Twirling lemma: permutation moments by cycle type')
    for name, t, *values in check_moments():
        print(f'  {name:17s} cycle type {str(t):13s} ' + '  '.join(str(v) for v in values))
    check_direct_twirl()
    print('  direct twirl of the four qubit port operator equals 1/16, '
          'plane embedding for d = 3, 4, 5 passed')
    check_qutrit()
    print('Qutrit protocol: M is positive, splits into positive refinements, moments 1, 1/3, 1/9')
    value = check_three_qubit_ports()
    print(f'Three qubit ports: Tr W = -2, Tr(W E_i) = {value}, the effects and their '
          'partial transposes on C have spectrum 1 (x3), 1/3 (x5), 2/3 (x1), 0 (x7)')
    print(f'One-way obstruction holds exactly for d = 2, 3; trine error {check_small():.6f} < 1/12')
