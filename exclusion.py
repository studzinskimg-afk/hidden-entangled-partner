"""Generate the numerical curves and markers for Figures 1 and 2."""
import argparse
import csv
from math import comb, log2, sqrt
from pathlib import Path


def error(n, x):
    """Minimum exclusion error for Schmidt weights x and 1-x."""
    if n == 2:
        return 0.5 - (sqrt(1-x*x) + sqrt(1-(1-x)**2))/4
    if x <= (n-2)/(n-1):
        return 0.0
    return (sqrt(1+(n-1)*x)-(n-1)*sqrt(1-x))**2/(n*n*2**(n-1))


def information(n, delta):
    if delta == 0:
        return log2(n/(n-1))
    if delta == 1/n:
        return 0.0
    return delta*log2(n*delta)+(1-delta)*log2(n*(1-delta)/(n-1))


def multiplicity(n, r):
    return comb(n, r)-(comb(n, r-1) if r else 0)


def discrimination(n):
    """Qubit PGM success from the spectrum of the sum of singlet projectors.

    At fixed total spin J=(n-1)/2-r the two port spins J +/- 1/2
    give eigenvalues (n-r+1)/2 and (r+1)/2. The second branch is
    absent at J=0. By permutation symmetry the trace of the square
    root in this sector is shared equally by the n signal projectors.
    The compression of the inverse square root to one signal is scalar
    on each spectator sector of dimension (2J+1) m(n-1,r).
    """
    total = 0.0
    for r in range((n-1)//2+1):
        width = n-2*r
        m = multiplicity(n-1, r)
        a = multiplicity(n, r)*sqrt((n-r+1)/2)
        if width > 1:
            a += multiplicity(n, r+1)*sqrt((r+1)/2)
        total += width*m*(a/(n*m))**2
    return total/2**(n-1)


def check_pgm(n):
    """Independent computational-basis PGM calculation for small n."""
    import numpy as np
    eye = np.eye(2**(n+1))
    signals = []
    for i in range(n):
        order = list(range(n+1))
        order[i], order[n] = n, i
        swap = np.arange(len(eye)).reshape((2,)*(n+1)).transpose(order).ravel()
        signals.append((eye-eye[swap])/2)
    w, v = np.linalg.eigh(sum(signals))
    keep = w > 1e-10
    inverse = (v[:, keep]/np.sqrt(w[keep])) @ v[:, keep].T
    compressed = signals[0] @ inverse @ signals[0]
    direct = np.linalg.norm(compressed)**2/2**(n-1)
    if abs(direct-discrimination(n)) > 1e-12:
        raise ArithmeticError(f'PGM mismatch at N={n}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('reproduction'))
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    for n in range(2, 7):
        check_pgm(n)
    tables = {
        'thresholds': [('N', 'critical_weight')],
        'pure_error': [('N', 'largest_weight', 'minimum_error')],
        'information': [('N', 'normalized_error', 'error', 'bits')],
        'pbm': [('N', 'discrimination', 'normalized_error', 'error', 'bits')],
    }
    for n in range(3, 11):
        tables['thresholds'].append((n, (n-2)/(n-1)))
    for n in (2, 3, 4, 5, 8):
        for x in sorted({i/1000 for i in range(500, 1001)} | ({(n-2)/(n-1)} if n>2 else set())):
            tables['pure_error'].append((n, x, error(n, x)))
    for n in (3, 4, 6, 10):
        for i in range(501):
            delta = i/(500*n)
            tables['information'].append((n, i/500, delta, information(n, delta)))
        alpha = discrimination(n)
        delta = (1-alpha)/(n-1)
        if not 0 < delta < 1/n:
            raise ArithmeticError(f'Unexpected PBM error at N={n}')
        tables['pbm'].append((n, alpha, n*delta, delta, information(n, delta)))
    for name, rows in tables.items():
        with (out / (name+'.csv')).open('x', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(rows)
    print('PGM checks passed for N=2 through 6. Wrote four CSV files.')


if __name__ == '__main__':
    main()
