"""Independent checks of the three-port example, compressed PGM moments
and first-effect expansion in Appendix E. Requires NumPy and SymPy.
"""
from math import comb, sqrt
import sympy as s
import numpy as np
from check_local import three_port_effects
from check_qubit import evaluate
from check_second_pbt import embed


def partial_transpose(e):
    return s.Matrix(16, 16, lambda r, t: e[2 * (r // 2) + t % 2, 2 * (t // 2) + r % 2])


def check_local_effect():
    _, F, E, P0 = three_port_effects()
    I = s.eye(16)
    F = {k: s.Matrix(v) for k, v in F.items()}
    E = list(map(s.Matrix, E))
    P = I[:, 0] * I[0, :]
    assert all(e * P == P / 3 for e in E)
    G = [E[0] - P / 3, E[1] + P / 3, E[2]]
    assert sum(G, s.zeros(16)) == I
    assert all(e.is_positive_semidefinite for e in G)
    assert all((I - F[i, 3]) * e == s.zeros(16) for i, e in enumerate(G))
    compression = partial_transpose(G[0]).extract([0, 3], [0, 3])
    assert compression.det() == -s.Rational(1, 36)
    print("Exact NPT counterexample. Principal submatrix:", compression)
    X = sum(F.values(), s.zeros(16))
    R = (I + F[0, 3]) * (I + F[1, 2]) / 4
    P0 = s.Matrix(P0)
    P2 = X * (X - 2 * I) / 24
    P1 = R - P0 * R - P2
    K = P0 * R * s.sqrt(s.Rational(2, 3)) + P2 / s.sqrt(3) + P1
    assert s.simplify(K**2 - E[0]) == s.zeros(16)
    # Trace out the second port A_2 (one of the affected retained ports).
    T = s.Matrix(
        8,
        8,
        lambda i, j: sum(
            K[(i // 4) * 8 + 4 * a + i % 4, (j // 4) * 8 + 4 * a + j % 4]
            for a in [0, 1]
        ),
    )
    f = s.expand(s.trace(T * T) * s.Rational(3, 32))
    assert f == s.Rational(7, 16) + 5 * s.sqrt(3) / 64 + s.sqrt(6) / 16
    print("Individual Bell fidelity:", f, "and 2(1-f) =", s.N(2 * (1 - f)))


def check_pgm_moments():
    for n in range(2, 8):
        I = np.eye(2 ** (n + 1))
        sing = np.array([0, 1, -1, 0]) / np.sqrt(2)
        ps = [embed(np.outer(sing, sing), [i, n], n + 1, 2) for i in range(n)]
        W = 4 * sum(ps) / n - I
        P = ps[0]
        T = 3 * (n - 1) / 4 * I
        for i in range(1, n):
            for j in range(i + 1, n):
                T += 2 * (0.25 * I - embed(np.outer(sing, sing), [i, j], n + 1, 2))
        for k, R in enumerate(
            [
                I,
                3 * I / n,
                (9 * I + 4 * T) / n**2,
                (27 * I + 28 * T) / n**3,
                (81 * I + 136 * T + 16 * T @ T) / n**4,
            ]
        ):
            err = P @ np.linalg.matrix_power(W, k) @ P - P @ R
            assert np.max(np.abs(err)) < 1e-12, (n, k, np.max(np.abs(err)))
    print("moments passed")


def check_spin_expansion():
    """Check the first-effect expansion in normalized Hilbert-Schmidt norm."""
    print("N, mode, n^(3/2) times normalized L2 error of first-effect expansion, exact-target moment 1/2")
    for N in (6, 10, 20, 50, 80, 150, 300, 400, 800):
        n = N - 1
        for mode in ("uniform", "opt", "fixed"):
            a, b, c = evaluate(N, mode, True)
            w = {"uniform": 1, "opt": 5 / 12, "fixed": 0}[mode]
            e2 = 0
            dydz = 0
            for delta, abc in zip((1, 0, -1), (a, b, c)):
                for r, val in abc.items():
                    j = n / 2 - r
                    R = j * (j + 1)
                    J = j + delta
                    x = (J * (J + 1) - R - 2) / 2
                    y = val * 3 * N / 4 - 1
                    pred = (
                        -(x + 1) / n
                        + (w * (2 * R - x * x) + (1 - w) * 2 * x * x) / n**2
                    )
                    pr = (
                        (comb(n, r) - (comb(n, r - 1) if r else 0))
                        * (2 * J + 1)
                        / (3 * (2**n))
                    )
                    e2 += pr * (y - pred) ** 2
                    dydz += pr * y * (R - 3 * n / 4)
                    if mode == "fixed" and (J < n / 2 or (J == n / 2 and delta == -1)):
                        assert abs(y + (x + 1) / (N + 2 * x + 3)) < 1e-10
            assert abs(dydz - 0.5) < 1e-10
            assert n**1.5 * sqrt(e2) < 12
            print(N, mode, round(n**1.5 * sqrt(e2), 6), dydz)


if __name__ == "__main__":
    check_local_effect()
    check_pgm_moments()
    check_spin_expansion()
