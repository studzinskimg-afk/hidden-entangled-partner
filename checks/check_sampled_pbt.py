"""Compute the complete qubit second-round comparison and verify the sampled protocol.

Run python3 checks/check_sampled_pbt.py > checks/second_round.csv from the project root.
The sampled calculation uses two types of tested port, as in Appendix E.
All dense matrices here are real in the chosen bases.
"""
import csv
import sys
from multiprocessing import get_context
from check_second_pbt import (
    dense,
    pgm_fidelity,
    second_round,
    sector,
    reduced_signal,
    root,
    seed,
    embed,
)
from fractions import Fraction
from math import comb
import numpy as np


def local_fidelity():
    T = reduced_signal(root(seed(2)), 3, 0, 1)
    V = np.kron(np.eye(4), np.array([[0.0, -1.0], [1.0, 0.0]]))
    T = V @ T @ V.T
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
    P = np.outer(singlet, singlet)
    A, B, C = (embed(P, x, 3, 2) for x in ((0, 1), (0, 2), (1, 2)))
    Q = np.eye(8) - A
    U = np.eye(8) - 2 * (A + B + C) / 3
    f = np.trace(T @ B)
    np.testing.assert_allclose(f, 7/16+5*np.sqrt(3)/64+np.sqrt(6)/16, atol=1e-13, rtol=0)
    p = 4 * f / 3
    # Test the full local state and its two-qubit partial trace.
    np.testing.assert_allclose(T, (1 - p) * U / 4 + p * (Q - U) / 2, rtol=0, atol=1e-12)
    D = np.trace(T.reshape(4, 2, 4, 2), axis1=1, axis2=3)
    np.testing.assert_allclose(D, (np.eye(4) - P) / 3, rtol=0, atol=1e-12)
    return f


f = local_fidelity()


def contribution(N, touched, all_m=False):
    """Trace for either type of tested port, including its multiplicity.

    Sites 0 and 1 are the two touched ports. Site 3 is the new input
    in the singlet frame. For an untouched test, site 2 is the tested
    port. For a touched test, site 0 is tested and site 2 is a dummy
    maximally mixed qubit so we can reuse sector() function.
    b is the number of untouched ports represented by a collective spin.
    """
    b = N - 3 if touched else N - 4
    n = N - 1
    p = 4 * f / 3
    total = 0.0
    for r in range(b // 2 + 1):
        s = b / 2 - r
        count = comb(b, r) - (comb(b, r - 1) if r else 0)
        # Invariant trace is even in m and constant for |m| <= s - 2.
        ms = [s + 2 - k for k in range(round(2 * s + 4) + 1)]
        low = max(0.0, s - 2)
        weights = {}
        for m in ms:
            j = m if all_m else max(abs(m), low)
            weights[j] = weights.get(j, 0) + 1
        block = 0.0
        for m, w in weights.items():
            size, bulk, pair = sector(s, m)
            I = np.eye(size)
            Q = 0.75 * I + pair(0, 1)  # Triplet on 0,1.
            S = n * I / 4 - bulk(3) - pair(0, 3) - pair(1, 3)
            if touched:
                # Spin-3/2 projector on sites 0,1,3.
                U = I / 2 + 2 * (pair(0, 1) + pair(0, 3) + pair(1, 3)) / 3
                state = ((1 - p) * U / 4 + p * (Q - U) / 2) / 2
                sig = I / 4 - pair(0, 3)
            else:
                S -= pair(2, 3)
                sig = I / 4 - pair(2, 3)
                state = Q @ sig / 3
            vals, V = np.linalg.eigh(S)
            keep = vals > 1e-9
            inv = (V[:, keep] / np.sqrt(vals[keep])) @ V[:, keep].T
            M = inv @ sig @ inv + V[:, ~keep] @ V[:, ~keep].T / n
            block += w * np.trace(M @ state)
        total += float(Fraction(count, 2**b)) * block
    return total * (2 if touched else N - 3) / 4


def sample(N, all_m=False):
    return contribution(N, True, all_m) + contribution(N, False, all_m)


def row(N):
    fresh = pgm_fidelity(N - 1)
    untouched = pgm_fidelity(N - 3)
    allports = sample(N)
    avg = second_round(N, "uniform")
    opt = second_round(N, "opt")
    assert (avg > fresh) == (N >= 10)
    assert (opt > fresh) == (N >= 10)
    assert (allports > untouched) == (N <= 8)
    assert min(avg, opt) > max(allports, untouched)
    return (
        N,
        fresh,
        avg,
        opt,
        untouched,
        allports,
        N * N * (avg - fresh),
        N * N * (opt - fresh),
        N * N * (fresh - untouched),
        N * (fresh - allports),
    )


if __name__ == "__main__":
    for n in range(5, 11):
        val = sample(n)
        ref = dense(n, sampled=True)
        other = sample(n, all_m=True)
        print(
            f"N={n}, absolute error against dense = {abs(val-ref):.3g}", file=sys.stderr
        )
        assert abs(val - ref) < 2e-11 and abs(val - other) < 2e-11
    for n in (15, 20, 50):
        assert abs(sample(n) - sample(n, all_m=True)) < 2e-11
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "N",
            "fresh_N_minus_1",
            "global_G_U",
            "global_joint_optimal",
            "untouched_N_minus_3",
            "sampled_all_N_minus_1",
            "N2_global_G_U_minus_fresh",
            "N2_global_joint_optimal_minus_fresh",
            "N2_fresh_minus_untouched",
            "N_fresh_minus_sampled_all",
        )
    )
    with get_context("spawn").Pool(4) as pool:
        writer.writerows(pool.imap(row, range(5, 401)))
    print("All checks passed for N=5 through 400.", file=sys.stderr)
