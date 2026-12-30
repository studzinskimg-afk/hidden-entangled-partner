"""Dense checks of the second-use obstruction for averaged three-port POVMs.

Run with Python 3 and NumPy. Port indices start at zero. The first measurement
uses tensor order A_1,...,A_N,C_1 and the canonical (positive-sign) Bell state.
The second measurement uses the surviving ports in order, then C_2.
All seeds, square roots and Bell isometries used here are real.
"""
from itertools import combinations
from math import comb, sqrt

import numpy as np


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)


def embed(op, sites, count, d):
    """Tensor op with identities and return to the original register order."""
    order = list(sites) + [j for j in range(count) if j not in sites]
    axes = [order.index(j) for j in range(count)]
    full = np.kron(op, np.eye(d ** (count - len(sites))))
    return full.reshape([d] * (2 * count)).transpose(
        axes + [a + count for a in axes]).reshape(full.shape)


def bell_columns(d, n, j):
    """Isometry from the n-1 other ports to |Phi>_{j,C} times those ports."""
    phi = np.eye(d).reshape(-1, 1) / sqrt(d)
    cols = np.kron(phi, np.eye(d ** (n - 1)))
    return np.moveaxis(cols.reshape([d] * (n + 1) + [-1]),
                       (0, 1), (j, n)).reshape(cols.shape)


def seed(d):
    """First three-port effect, including the common-kernel term."""
    I = np.eye(d ** 4)
    swap = np.eye(d ** 2).reshape(d, d, -1).swapaxes(0, 1).reshape(d**2, d**2)
    F12, F13, F23 = (embed(swap, pair, 4, d)
                     for pair in combinations(range(3), 2))
    effect = np.zeros_like(I)
    D = I.copy()
    for t in (1, -1):
        # Use an orthonormal basis of the two-port swap eigenspace.
        vals, vecs = np.linalg.eigh(swap)
        K1 = bell_columns(d, 3, 0) @ vecs[:, vals * t > 0]
        tensor = K1.reshape(d, d, d, d, -1)
        K2 = tensor.transpose(2, 0, 1, 3, 4).reshape(K1.shape)
        K3 = tensor.transpose(1, 2, 0, 3, 4).reshape(K1.shape)
        M = (K2 - K3) / sqrt(2 * (1 - t / d))
        a = d / (2 * (d - t))
        effect += (1 - a) * (M @ M.T)
        D -= K1 @ K1.T + M @ M.T
        r = (1 + 2 * t / d) / 3
        if r > 0:
            U = (K1 + K2 + K3) / (3 * sqrt(r))
            L = (U - sqrt(r) * K1) / sqrt(1 - r)
            effect += a * (L @ L.T)
            D -= L @ L.T
    delta = 1 / (d * (d**2 - 1) * (d**2 - 2))
    Z = F23 - (F12 + F13 + F23) / 3
    same(D @ D, D)
    return effect + D @ (I / 3 - delta * Z) @ D


def root(effect):
    same(effect, effect.T)
    vals, vecs = np.linalg.eigh(effect)
    assert vals.min() > -1e-11
    # Remove numerical zero eigenvalues before taking square roots.
    H = (vecs * np.sqrt(np.where(vals > 1e-11, vals, 0))) @ vecs.T
    same(H @ H, effect)
    return H


def check(N, d):
    n, L = N - 1, d ** (N - 1)
    size = d ** (N + 1)
    local = seed(d)
    ports = range(N)
    others = [[j for j in ports if j != i] for i in ports]
    G = [sum(embed(local, (i, j, k, N), N + 1, d)
             for j, k in combinations(others[i], 2)) / comb(N, 3)
         for i in ports]
    same(sum(G), np.eye(size))

    # Check port transpositions and one complex collective rotation.
    rng = np.random.default_rng(7)
    U, _ = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    W = U.conj()
    for _ in ports:
        W = np.kron(U, W)
    indices = np.arange(size).reshape([d] * (N + 1))
    for a, b in combinations(ports, 2):
        perm = indices.swapaxes(a, b).ravel()
        for i in ports:
            dest = {a: b, b: a}.get(i, i)
            same(G[i][np.ix_(perm, perm)], G[dest])

    x = np.eye(size)[:, 0]
    y = np.zeros((N, size))
    for k in ports:
        for a in range(1, d):
            y[k, a * (d ** (N - k) + 1)] = 1 / sqrt(d - 1)
    v = np.eye(d * L)[:, 1]  # |0^n> |1>
    amplitudes, weights = [], []
    for i in ports:
        same(G[i] @ bell_columns(d, N, i), 0)
        H = root(G[i])
        same(W @ H, H @ W)
        p = np.sum(H**2) / size
        same(p, 1 / N)

        # Compress to x, y_i and the symmetric combination of the other y_j.
        S = np.column_stack((x, y[i], y[others[i]].sum(axis=0) / sqrt(n)))
        h = S.T @ H @ S
        same(H @ S, S @ h)
        same(h @ np.array([1, sqrt(d - 1), 0]), 0)
        same((h @ h)[0, 2], 1 / (N * sqrt(n * (d - 1))))
        predicted = 1 / (N * n * (d - 1) * sqrt(d) * np.trace(h))

        # Kraus operators K_ab = <a|H|b>/d on surviving Alice registers.
        # The discarded two-register space is ordered (A_i,C_1).
        order = [i, N] + others[i]
        tensor = H.reshape([d] * (2 * N + 2))
        blocks = tensor.transpose(order + [a + N + 1 for a in order])
        blocks = blocks.reshape(d*d, L, d*d, L)
        K = blocks.transpose(0, 2, 1, 3).reshape(d**4, L, L) / d
        X = rng.normal(size=(L, L))
        grouped = blocks.reshape(size, size)
        direct = grouped @ np.kron(np.eye(d*d), X) @ grouped.T / d**2
        same(direct.reshape(d*d, L, d*d, L).trace(axis1=0, axis2=2),
             (K @ X @ K.transpose(0, 2, 1)).sum(axis=0))

        for t, j in enumerate(others[i]):
            # Apply the map to the Bell projector times spectator identities
            # by transforming its orthonormal columns with each Kraus operator.
            cols = bell_columns(d, n, t)
            images = (K @ cols.reshape(L, -1)).reshape(d**4, d * L, L // d)
            raw = (images @ images.transpose(0, 2, 1)).sum(axis=0)
            same(np.trace(raw), p * (L // d))
            theta = raw / (p * (L // d))

            # Independent check from the postmeasurement pure state H/sqrt(size):
            # keep surviving A's and B_j only, then relabel B_j as C_2.
            keep = others[i] + [N + 1 + j]
            discard = [a for a in range(2 * N + 2) if a not in keep]
            psi = tensor.transpose(keep + discard).reshape(d * L, -1) / sqrt(size)
            same(psi @ psi.T / p, theta)

            # Block index 1 is (output 00, input 01). Column 0 sets the
            # other n-1 ports to zero. Undo the factor 1/d for the raw block.
            image = d * images[1, :, 0]
            amplitude = v @ image
            same(image, predicted * v)
            assert amplitude > 1e-10
            weight = (amplitude / d)**2 / (p * (L // d))
            assert np.linalg.eigvalsh(theta - weight * np.outer(v, v)).min() > -2e-11
            same(theta @ v, (v @ theta @ v) * v)
            amplitudes.append(amplitude)
            weights.append(weight)
    same(amplitudes, amplitudes[0])
    same(weights, weights[0])
    print(f'N={N} d={d}  ordered pairs={len(weights):2d}  '
          f'block amplitude={min(amplitudes):.9f}  '
          f'common weight >= {min(weights):.6e}  passed')


if __name__ == '__main__':
    for N, d in [(3, 2), (4, 2), (3, 3), (4, 3), (3, 4)]:
        check(N, d)
