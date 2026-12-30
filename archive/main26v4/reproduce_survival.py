#!/usr/bin/env python3
"""Reproduce Figure 3 and check the qubit survival probabilities for N=3,...,300."""
import argparse
import csv
import math
import os
import platform
import tempfile
from itertools import combinations
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


TABLE_PORTS = (3, 4, 5, 6, 8, 10, 20, 40, 80, 200, 300)
CASES = ("boundary", "optimal", "triple-average")
OUTPUTS = ("fig_survival_v3.pdf", "survival_values.csv", "survival_table.csv", "numerical_report.txt")


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def multiplicity(n, r):
    return math.comb(n, r) - (math.comb(n, r-1) if r else 0)


def seeds(n):
    """Solve the independent scalar problems using the harmonic-root equation."""
    k = (n-3)//2
    r = np.arange(1, k+1, dtype=float)
    s = n - 2*r
    alpha = (s-2)*(n-r)/(s-1)            # alpha_{r+1}
    gamma = r*(s+2)/(s+1)                # gamma_{r-1}
    plus = (r+1)*(s+1)/(2*(s-1))         # beta_r^+
    minus = (n-r+1)*(s-1)/(2*(s+1))      # beta_r^-

    def stationarity(b):
        a = (1-plus*b)/alpha
        c = (1-minus*b)/gamma
        return 1-((s+1)*np.sqrt(b/a)+(s-1)*np.sqrt(b/c))/(2*s)

    low = np.zeros_like(s)
    high = 1/np.maximum(plus, minus)
    for _ in range(60):
        b = (low+high)/2
        increase = stationarity(b) > 0
        low = np.where(increase, b, low)
        high = np.where(increase, high, b)
    opt = (low+high)/2
    residual = float(np.max(np.abs(stationarity(opt)), initial=0))
    check(residual < 1e-11, f"N={n} stationarity residual {residual}")
    triple = 4/(3*n)*(1+(s*s-4)/(2*(n-1)*(n-2)))
    result = {}
    for case, middle in zip(CASES, (np.zeros_like(s), opt, triple)):
        a = np.r_[1/n, (n-3)/((n-1)*(n-2)), (1-plus*middle)/alpha]
        b = np.r_[2/(n-1), middle]
        c = (1-minus*middle)/gamma
        if n % 2:
            c = np.r_[c, 4/(3*(n-1))]
        else:
            b = np.r_[b, 4/(3*n)]
            c = np.r_[c, 2*(2*n-1)/(3*n*(n-2))]
        result[case] = a, b, c
    return result, residual


def scalar_metrics(n, seed):
    """Use Schur multiplicities to check every completeness block and trace."""
    a, b, c = seed
    m = [multiplicity(n-1, r) for r in range(len(a))]
    h = [multiplicity(n, r) for r in range(n//2+1)]
    upper = np.zeros(len(h))
    lower = np.zeros((n+1)//2)
    for r, x in enumerate(a):
        upper[r] += n*m[r]/h[r]*x
    for r, x in enumerate(b):
        dim = n-2*r
        upper[r+1] += n*m[r]/h[r+1]*(dim+1)/(2*dim)*x
        lower[r] += n*m[r]/h[r]*(dim-1)/(2*dim)*x
    for r, x in enumerate(c):
        lower[r+1] += n*m[r]/h[r+1]*x
    residual = float(np.max(np.abs(np.r_[upper, lower]-1)))
    minimum = float(min(x.min() for x in seed))
    check(minimum >= 0 and residual < 1e-12, f"N={n} invalid coefficients")
    # Normalize each trace term by 2^N before squaring.
    trace = math.fsum(m[r]*(n-2*r+offset)/2**n*math.sqrt(x)
                      for branch, offset in zip(seed, (2, 0, -2))
                      for r, x in enumerate(branch))
    return (n/3)*trace**2, residual, minimum


def scalar_row(n, values, derivative):
    metrics = [scalar_metrics(n, values[case]) for case in CASES]
    (fc, rc, mc), (fo, ro, mo), (fu, ru, mu) = metrics
    check(0 <= min(fc, fu) and max(fc, fu) <= fo+1e-13 and fo <= 1,
          f"N={n} inconsistent fidelities")
    return dict(ports=n, boundary_fidelity=fc, boundary_infidelity=1-fc,
                optimized_fidelity=fo, optimized_infidelity=1-fo,
                scaled_optimized_infidelity=n*(1-fo), averaged_fidelity=fu,
                averaged_infidelity=1-fu, scaled_averaged_infidelity=n*(1-fu),
                averaged_completeness_residual=ru, free_parameters=(n-3)//2,
                minimum_coefficient=min(mc, mo, mu),
                boundary_completeness_residual=rc,
                optimized_completeness_residual=ro,
                relative_stationarity_residual=derivative)


def spin_basis(n):
    """Build projectors on A_1...A_N,C using the singlet frame on C.

    For m qubits, S^2 = m(4-m)I/4 + sum of all pair swaps.
    Projectors are spectral polynomials in the two commuting spin squares.
    """
    size = 2**(n+1)
    eye = np.eye(size)
    swap = {}
    triplet = {}
    for i, j in combinations(range(n+1), 2):
        order = list(range(n+1))
        order[i], order[j] = j, i
        idx = np.arange(size).reshape((2,)*(n+1)).transpose(order).ravel()
        swap[i, j] = swap[j, i] = eye[idx]
        triplet[i, j] = triplet[j, i] = (eye+eye[idx])/2
    swap[0, 0] = eye

    def projectors(sites):
        m = len(sites)
        spin2 = sum((swap[p] for p in combinations(sites, 2)), m*(4-m)/4*eye)
        eigenvalues = {j: j*(j+2)/4 for j in range(m, -1, -2)}  # j = twice spin
        result = {}
        for j, lam in eigenvalues.items():
            p = eye
            for other in eigenvalues.values():
                if other != lam:
                    p = p @ ((spin2-other*eye)/(lam-other))
            result[j] = p
        return result

    spectator = projectors(range(1, n))
    total = projectors(range(n+1))
    distinguished = triplet[0, n]
    bases = []
    for delta, count in zip((2, 0, -2), ((n+1)//2, n//2, (n-1)//2)):
        branch = []
        for r in range(count):
            j = n-1-2*r
            p = distinguished @ spectator[j] @ total[j+delta]
            rank = (j+delta+1)*multiplicity(n-1, r)
            check(abs(np.trace(p)-rank) < 1e-9, f"N={n} projector rank")
            branch.append((p+p.T)/2)
        bases.append(branch)

    # Independently form each three-port measurement from its pair projectors.
    # Average the effects before taking a square root.
    direct = np.zeros_like(eye)
    for j, k in combinations(range(1, n), 2):
        r0 = triplet[0, n] @ triplet[j, k]
        rj = triplet[j, n] @ triplet[0, k]
        rk = triplet[k, n] @ triplet[0, j]
        direct += np.linalg.solve(r0+rj+rk, r0)
    return bases, swap, eye-distinguished, direct/math.comb(n, 3)


def matrix_checks(n, values):
    """Check all three seeds using computational-basis matrices, N=3,...,6."""
    bases, swap, singlet, direct = spin_basis(n)
    eye = np.eye(2**(n+1))
    norm = np.linalg.norm
    for case, seed in values.items():
        terms = [(x, p) for xs, ps in zip(seed, bases) for x, p in zip(xs, ps)]
        effect = sum(x*p for x, p in terms)
        root = sum(math.sqrt(x)*p for x, p in terms)
        orbit = sum(swap[0, i] @ effect @ swap[0, i] for i in range(n))
        # Bell contraction on N-1 retained pairs, independent of trace formula.
        L = 2**(n-1)
        z = np.trace(root.reshape(2, L, 2, 2, L, 2), axis1=1, axis2=4)
        score = n*norm(z.ravel())**2/(4*L*L)
        residuals = dict(completeness=norm(orbit-eye), kernel=norm(effect @ singlet),
                         square_root=norm(root @ root-effect),
                         positivity=max(0, -np.linalg.eigvalsh(effect)[0]),
                         root_positivity=max(0, -np.linalg.eigvalsh(root)[0]),
                         fidelity_error=abs(score-scalar_metrics(n, seed)[0]))
        if case == "triple-average":
            residuals["physical_triple_average"] = norm(effect-direct)
        check(all(x < 1e-9 for x in residuals.values()),
              f"N={n} {case} matrix checks failed {residuals}")
        yield f"N={n} {case} F={score:.15f} " + " ".join(
            f"{k}={v:.3e}" for k, v in residuals.items())


def plot_results(rows, output):
    """Plot joint infidelity for the four implementations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = np.array([row["ports"] for row in rows])
    y = [np.array([row[key+"_infidelity"] for row in rows])
         for key in ("boundary", "optimized", "averaged")]
    blue = "#1656c1"
    # The N=3 value is the fidelity of the sampled instrument for every N.
    with plt.rc_context({"font.family": "DejaVu Serif", "mathtext.fontset": "cm",
                         "font.size": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(4.6, 3.1), constrained_layout=True)
        ax.loglog(n, y[0], color="#222222", lw=1.35,
                  label=r"Boundary Lüders (free $b_r=0$)")
        ax.loglog(n, np.full(n.shape, y[1][0]), color="#c0392b", ls="-.", lw=1.45,
                  label=rf"Sampled 3-port circuit ($\approx {y[1][0]:.3f}$)")
        ax.loglog(n, y[2], color=blue, ls="--", lw=1.5,
                  label=r"Global Lüders for $G^{\mathrm{U}}$")
        ax.loglog(n, y[1], color="#0d8a72", lw=2, label="Optimal global Lüders")
        ax.loglog(n, 1/(8*n), color="#666666", ls=":", lw=1.3,
                  label=r"Leading asymptote $1/(8N)$")
        ax.set(xlim=(2.8, 320), ylim=(2.5e-4, .55), xlabel=r"Number of ports $N$",
               ylabel=r"Joint Bell infidelity $1-F_{\mathrm{surv}}^{(N)}$")
        ax.grid(which="major", color="#e5e5e5", lw=.6)
        ax.legend(loc="center right", bbox_to_anchor=(.99, .62), framealpha=.95,
                  edgecolor="#dddddd", fontsize=7.5, handlelength=2.)
        fig.savefig(output/"fig_survival_v3.pdf", facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)

    return matplotlib.__version__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("survival_reproduction"),
                        help="Directory for generated files. Existing outputs are protected.")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    if any((output/f).exists() for f in OUTPUTS):
        parser.error("Output files already exist. Choose a new --output-dir.")

    rows, checks = [], []
    for n in range(3, 301):
        values, derivative = seeds(n)
        rows.append(scalar_row(n, values, derivative))
        if n <= 6:
            checks.extend(matrix_checks(n, values))

    with tempfile.TemporaryDirectory(dir=output) as cache:
        os.environ["MPLCONFIGDIR"] = str(Path(cache).resolve())
        mpl_version = plot_results(rows, output)
    with (output/"survival_values.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    table = []
    for n in TABLE_PORTS:
        row = rows[n-3]
        table.append([n] + [f"{row[key]:.9f}" for key in (
            "optimized_fidelity", "optimized_infidelity", "scaled_optimized_infidelity")])
    with (output/"survival_table.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["N", "F_opt", "1-F_opt", "N*(1-F_opt)"])
        writer.writerows(table)
    completeness = max(v for row in rows for k, v in row.items() if "completeness" in k)
    derivative = max(row["relative_stationarity_residual"] for row in rows)
    report = [
        f"Python {platform.python_version()}, NumPy {np.__version__}, Matplotlib {mpl_version}",
        "All checks passed for global Lüders implementations.",
        "Scalar calculation for Figure 3 from N=3 through N=300.",
        f"Maximum completeness residual {completeness:.3e}",
        f"Maximum relative stationarity residual {derivative:.3e}",
        f"Sampled three-port implementation F = {rows[0]['optimized_fidelity']:.15f} for all N",
        "Finite calculations do not prove asymptotic statements.",
        "", "N, F_opt, 1-F_opt, N*(1-F_opt)",
        *[", ".join(map(str, entry)) for entry in table],
        "", "Computational-basis checks using unnormalized Frobenius norms.",
        "Positivity errors report the size of any negative minimum eigenvalue.",
        *checks,
    ]
    text = "\n".join(report) + "\n"
    (output/"numerical_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
