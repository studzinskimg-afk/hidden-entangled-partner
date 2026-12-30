"""Rebuild the data figures for the port exclusion manuscript (v14).

Run python plot_figures.py with NumPy and Matplotlib installed. The spin-sector
calculation in checks/check_qubit.py uses only the Python standard library.
The data figures of the main text are fig_pure_phase, fig_joint and
fig_second_round. fig_information belongs to the separate note.
"""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "checks"))

from check_qubit import evaluate

INK, BLUE, ORANGE = "#202833", "#1262AA", "#BC4B0D"
GREEN, PURPLE, GRID = "#007C69", "#884282", "#DBDFE4"

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9.3,
    "axes.labelsize": 9.7,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.4,
    "ytick.major.pad": 2.4,
    "legend.fontsize": 8.8,
    "legend.frameon": True,
    "legend.framealpha": 1,
    "legend.edgecolor": "none",
    "legend.facecolor": "white",
    "legend.fancybox": False,
    "legend.handlelength": 2.3,
    "legend.handletextpad": 0.52,
    "legend.labelspacing": 0.23,
    "legend.borderaxespad": 0.28,
    "lines.linewidth": 1.45,
    "pdf.fonttype": 42,
    "pdf.compression": 9,
    "path.simplify": False,
})


def panels(height, titles, bounds=((0.50, 2.86), (4.04, 2.86))):
    fig = plt.figure(figsize=(7.05, height))
    axes = []
    for title, (start, width) in zip(titles, bounds):
        rect = [start / 7.05, 0.45 / height,
                width / 7.05, (height - 0.74) / height]
        ax = fig.add_axes(rect)
        ax.set_title(title, loc="left", pad=5.0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.46)
        axes.append(ax)
    return fig, axes


def save(fig, name, title):
    fig.savefig(HERE / name, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def port_scale(ax, ticks):
    ax.set_xscale("log")
    ax.set_xlim(ticks[0] / 1.05, ticks[-1] * 1.05)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: str(int(x))))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Number of ports $N$", labelpad=2)


def joint_figure():
    ports = np.arange(3, 301)
    optimum, averaged = [
        1 - np.array([evaluate(int(n), mode) for n in ports])
        for mode in ("opt", "uniform")
    ]
    np.testing.assert_allclose(
        1 - optimum[[0, 1, 2, 7, -1]],
        [0.70208645, 0.93087218, 0.95806067, 0.98537286, 0.99958164],
        atol=5e-9, rtol=0)
    np.testing.assert_allclose(optimum[:2], averaged[:2])
    assert np.all(averaged >= optimum - 1e-13)
    sampled = optimum[0]  # Pairs outside the sampled triple are untouched.
    fig, (left, middle, right) = panels(
        2.52, ["(a)  Joint infidelity", "(b)  Scaled infidelity", r"(c)  Fixed POVM, $N=100$"],
        bounds=((0.54, 1.71), (2.93, 1.71), (5.23, 1.71)))
    port_scale(left, [3, 5, 10, 30, 100, 300])
    port_scale(middle, [5, 10, 30, 100, 300])

    left.set_yscale("log")
    left.set_ylim(0.00018, 1.)
    left.yaxis.set_minor_locator(NullLocator())
    left.set_yticks([0.001, 0.01, 0.1, 1])
    left.set_ylabel(r"$1-F$", labelpad=1.6)
    left.plot([3, 300], [sampled] * 2, color=ORANGE, lw=1.65)
    left.text(300, sampled * 1.20, "Sampled measurement (29.8%)", color=ORANGE,
              ha="right", va="bottom", fontsize=8.8)

    # Distinct line styles and open markers reveal the near coincidence at large N.
    marks = [n - 3 for n in [3, 4, 5, 6, 7, 8, 10, 13, 17, 22, 30, 40, 55,
                              75, 100, 130, 175, 230, 300]]
    for ax, scale, start in [(left, 1, 0), (middle, ports, 2)]:
        ax.plot(ports[start:], (scale * averaged)[start:], color=BLUE, lw=1.8,
                label=r"Global Lüders ($G^{\mathrm{U}}$)")
        ax.plot(ports[start:], (scale * optimum)[start:], color=INK, lw=0.9, ls=(0, (3.2, 2.1)),
                marker="o", mfc="white", mec=INK, mew=0.8, ms=3.15,
                markevery=[i - start for i in marks if i >= start], label="Global optimum")
    left.legend(loc="lower left", handlelength=1.45, fontsize=8.55)
    middle.set_ylim(0.119, 0.226)
    middle.set_yticks([0.125, 0.150, 0.175, 0.200, 0.225])
    middle.set_ylabel(r"$N(1-F)$", labelpad=1.8)
    middle.axhline(1 / 8, color=GREEN, ls=(0, (2.5, 1.8)), lw=1.0, zorder=1.7,
                  label=r"Limit $1/8$")
    middle.legend(loc="upper right", handlelength=1.45, fontsize=8.55)

    # Uniformly sampling an m-subset, then using its averaged-triple Lüders
    # instrument, preserves the N-port POVM. The N-m untouched pairs have unit
    # fidelity, so reuse the m-port values already computed for panel (a).
    n = 100
    accessible = ports[ports <= n]
    percent = 100 * averaged[ports <= n]
    np.testing.assert_allclose(percent[[0, -1]], [29.79135505, 0.12813574],
                               atol=5e-9, rtol=0)
    right.set_xlim(0, 103)
    right.set_xticks([3, 20, 40, 60, 80, 100])
    right.set_xlabel(r"Accessible ports $m$", labelpad=2)
    right.set_yscale("log")
    right.set_ylim(0.08, 50)
    right.set_yticks([0.1, 1, 10], ["0.1%", "1%", "10%"])
    right.yaxis.set_minor_locator(NullLocator())
    right.set_ylabel(r"$1-F$", labelpad=1.5)
    right.plot(accessible, percent, color=PURPLE, lw=1.55,
               marker="o", markevery=[m-3 for m in (5, 10, 20, 40, 60, 80)],
               mfc="white", mec=PURPLE, mew=0.9, ms=3.4)
    first = np.flatnonzero(percent < 1)[0]
    assert accessible[first] == 15 and np.all(np.diff(percent) < 0)
    threshold = (accessible[first], percent[first])
    right.plot(*threshold, "o", color=PURPLE, mec="white", mew=0.6, ms=5.4)
    right.annotate(r"Below 1% from $m=15$", threshold, xytext=(63, 3),
                   color=PURPLE, fontsize=8.7, ha="center", va="center",
                   arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.75,
                                   connectionstyle="angle,angleA=180,angleB=35",
                                   shrinkA=1.5, shrinkB=4))
    for i, color, offset, align, digits in [(0, ORANGE, (5, 0), "left", 2),
                                             (-1, BLUE, (0, 14), "right", 3)]:
        point = (accessible[i], percent[i])
        right.plot(*point, "o", color=color, mec="white", mew=0.6, ms=5.8)
        right.annotate(f"{percent[i]:.{digits}f}%", point, xytext=offset,
                       textcoords="offset points", ha=align, va="center",
                       color=color, fontsize=9.2)
    save(fig, "fig_joint_v14.pdf", "Joint infidelity, its leading coefficient and port access")


def normalized_error(n, x):
    """Return N * 2**(N-1) times the optimal error for a pure two-qubit state."""
    if n == 2:
        return 2 - np.sqrt(1 - x*x) - np.sqrt(1 - (1 - x)**2)
    delta = np.sqrt(1 + (n - 1)*x) - (n - 1)*np.sqrt(1 - x)
    return np.maximum(delta, 0)**2 / n


def pure_figure():
    fig = plt.figure(figsize=(3.42, 2.30))
    right = fig.add_axes([.158, .215, .812, .755])
    right.spines[["right", "top"]].set_visible(False)
    right.set_axisbelow(True)
    right.grid(axis="y", color=GRID, linewidth=0.46)

    # Densify near x=1, where the derivative diverges.
    x = 1 - np.linspace(np.sqrt(0.5), 0, 1001)**2
    x[0] = 0.5
    right.set_xlim(0.5, 1.003)
    right.set_ylim(0, 1.035)
    right.set_xlabel(r"Largest Schmidt weight $\lambda_{\max}$", labelpad=2)
    right.set_ylabel(r"$N\,2^{N-1} P_{\rm excl}$", labelpad=1.8)
    right.set_xticks(np.arange(5, 11)/10)
    right.tick_params(axis="x", pad=4.0)
    right.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    styles = [(2, INK, "solid"), (3, BLUE, "solid"), (4, ORANGE, (0, (4, 1.5))),
              (6, GREEN, (0, (5, 1.4, 1.2, 1.4))), (10, PURPLE, (0, (1.6, 1.4)))]
    for n, color, style in styles:
        root = 1 - 1/(n-1)
        assert np.isclose(normalized_error(n, 1.), 1.)
        if n >= 3:
            assert normalized_error(n, root) < 1e-25
            right.plot(root, 0, "o", color=color, ms=3.9, clip_on=False, zorder=5)
        values = np.r_[root, x[x > root]] if n >= 3 else x
        right.plot(values, normalized_error(n, values), color=color,
                   ls=style, label=rf"$N={n}$")
    right.legend(loc="upper left", ncol=2, columnspacing=1.1)
    save(fig, "fig_pure_phase_v14.pdf", "Normalized qubit exclusion error for a pure state")


def second_round_figure():
    """Reproduce both panels from check_sampled_pbt.py output."""
    data = np.loadtxt(HERE / "checks/second_round.csv", delimiter=",", skiprows=1)
    ports, fresh, average, optimum, untouched, all_ports = data[:, :6].T
    np.testing.assert_array_equal(ports, np.arange(5, 401))
    np.testing.assert_allclose(average[[0, 5]], [0.70035958, 0.91636464],
                               atol=5e-9, rtol=0)
    n = ports - 1
    fig, (a, b) = panels(2.77, ["(a)   Global Lüders measurements", "(b)   Sampled triple"],
                         bounds=((0.56, 2.77), (4.13, 2.81)))
    for ax in (a, b):
        port_scale(ax, [5, 10, 30, 100, 400])
    a.set_ylim(-.63, .50)
    a.set_yticks([-.5, -.25, 0, .25])
    a.set_ylabel(r"$n^2[F_2-F_e(n,2)]$", labelpad=1.8)
    a.axhline(0, color=INK, lw=.65, zorder=1.6)
    a.axhline(3/8, color=GREEN, ls=(0, (1.35, 1.6)), lw=1.25)
    a.text(5.25, .40, r"Limit $3/8$", color=GREEN, va="bottom")
    marks = [j-5 for j in (5, 6, 8, 10, 13, 17, 22, 30, 40, 55, 80, 120, 200, 400)]
    a.plot(ports, n*n*(average-fresh), color=BLUE, lw=1.75, label=r"$G^{\mathrm{U}}$")
    a.plot(ports, n*n*(optimum-fresh), color=INK, lw=1., ls=(0, (3.2, 2.1)),
           marker="o", mfc="white", mec=INK, mew=0.8, ms=3.35, markevery=marks,
           label=r"$F_{\mathrm{joint}}$-optimal")
    a.legend(loc="lower right")
    b.set_yscale("log")
    b.set_ylim(5.e-6, .55)
    b.set_yticks([1e-5,1e-4,1e-3,1e-2,1e-1])
    b.yaxis.set_minor_locator(NullLocator())
    b.set_ylabel(r"$F_e(n,2)-F_2$", labelpad=1.8)
    f = 7/16 + 5*np.sqrt(3)/64 + np.sqrt(6)/16
    b.plot(ports, fresh-all_ports, color=PURPLE, lw=1.9,
           marker="o", ms=3.5, markevery=marks, label=r"All $n$ pairs")
    b.plot(ports, fresh-untouched, color=ORANGE, lw=1.9,
           marker="s", ms=3.3, markevery=marks, label=r"$n-2$ untouched pairs")
    for leading in (2*(1-f)/n,1.5/n**2):
        b.plot(ports, leading, color=INK, ls=(0,(1.3,1.7)), lw=1.05)
    b.text(80, 0.011, r"$2(1-f)/n$", color=PURPLE, va="bottom")
    b.text(102, .00025, r"$3/(2n^2)$", color=ORANGE, va="bottom")
    b.legend(loc="lower left", fontsize=8.4, borderaxespad=.1)
    save(fig, "fig_second_round_v14.pdf", "Second-round PBT on retained qubit pairs")

def qubit_pgm_fidelity(n):
    """Qubit deterministic PBT formula in the total-spin decomposition."""
    from math import comb, sqrt
    def multiplicity(k):
        return comb(n, k) - (comb(n, k-1) if k else 0)
    return sum((sqrt((n+1-2*k)*multiplicity(k)) +
                sqrt((n-1-2*k)*multiplicity(k+1)))**2
               for k in range((n-1)//2+1)) / (2**(n+2))


def information_figure():
    fig = plt.figure(figsize=(3.42, 2.11))
    ax = fig.add_axes([.153, .224, .812, .737])
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.46)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1.013)
    ax.set_ylim(0, 0.61)
    ax.set_xticks(np.linspace(0., 1., 6), ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_yticks([0., .2, .4, .6], ["0", "0.2", "0.4", "0.6"])
    ax.set_xlabel(r"Normalized exclusion error $N\delta$", labelpad=1.8)
    ax.set_ylabel(r"Minimum $I(S;Y)$ (bits)", labelpad=2.0)
    styles = [(3, BLUE, "solid"), (4, ORANGE, (0, (4, 1.5))),
              (6, GREEN, (0, (5, 1.4, 1.2, 1.4))), (10, PURPLE, (0, (1.6, 1.4)))]
    x = np.linspace(0., 1., 600)**2
    for n, color, style in styles:
        def bits(u):
            p = u/n
            return (np.log2(n) + p*np.log2(np.maximum(p, 1e-100)) +
                    (1-p)*np.log2((1-p)/(n-1)))
        v = (n-4*qubit_pgm_fidelity(n))/(n-1)
        assert 0 < v < 1 and abs(bits(1)) < 1e-12
        ax.plot(x, bits(x), ls=style, color=color, label=rf"$N={n}$")
        ax.plot(0, bits(0), "o", color=color, ms=3.8, clip_on=False, zorder=5)
        ax.plot(v, bits(v), "D", color=INK, mec="white", mew=.5, ms=5.1, zorder=5)
    ax.plot([], [], "D", color=INK, ms=4.6, label="PBM")
    ax.legend(loc="upper right", ncol=2, columnspacing=1.1)
    save(fig, "fig_information_v14.pdf", "Minimum mutual information and the pretty bad measurement")


if __name__ == "__main__":
    information_figure()
    pure_figure()
    joint_figure()
    second_round_figure()
