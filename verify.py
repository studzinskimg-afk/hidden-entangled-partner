"""Run the numerical checks and compare the recomputed fidelities with the paper's data."""

import io
from pathlib import Path
import subprocess
import sys

import numpy as np


CHECKS = Path(__file__).resolve().parent / "checks"


def read_scan(text):
    stream = io.StringIO(text)
    header = stream.readline().strip()
    values = np.loadtxt(stream, delimiter=",")
    if values.shape != (396, 10) or not np.isfinite(values).all():
        raise ValueError("Expected 396 finite rows with ten columns each")
    ports, fresh, uniform, optimal, untouched, sampled = values[:, :6].T
    np.testing.assert_array_equal(ports, np.arange(5, 401))

    # The CSV diagnostics use N. The plotted gain in Fig. 4(a) uses (N - 1)^2.
    scaled = np.column_stack((
        ports**2 * (uniform - fresh),
        ports**2 * (optimal - fresh),
        ports**2 * (fresh - untouched),
        ports * (fresh - sampled),
    ))
    np.testing.assert_allclose(values[:, 6:], scaled, rtol=0, atol=2e-11)
    for global_fidelity in (uniform, optimal):
        np.testing.assert_array_less(np.maximum(untouched, sampled), global_fidelity)
        np.testing.assert_array_less(global_fidelity[ports < 10], fresh[ports < 10])
        np.testing.assert_array_less(fresh[ports >= 10], global_fidelity[ports >= 10])
    np.testing.assert_array_less(untouched[ports < 9], sampled[ports < 9])
    np.testing.assert_array_less(sampled[ports >= 9], untouched[ports >= 9])
    return header, values[:, 1:6]


def main():
    if not __debug__:
        sys.exit("Run without -O or PYTHONOPTIMIZE so that all assertions are enabled.")
    for name in (
        "qubit", "channels", "seed", "local", "baselines", "reuse",
        "forgotten", "second_fidelity", "contraction", "access", "second_pbt",
        "asymptotics",
    ):
        script = CHECKS / f"check_{name}.py"
        print(f"== {script.name} ==", flush=True)
        subprocess.run([sys.executable, str(script)], check=True)

    print("== check_sampled_pbt.py ==", flush=True)
    header, reference = read_scan((CHECKS / "second_round.csv").read_text())
    output = subprocess.check_output(
        [sys.executable, str(CHECKS / "check_sampled_pbt.py")], text=True
    )
    new_header, recomputed = read_scan(output)
    if new_header != header:
        raise ValueError("The reference and recomputed CSV headers differ")
    np.testing.assert_allclose(recomputed, reference, rtol=0, atol=2e-11)
    error = np.max(np.abs(recomputed - reference))
    print(f"All 13 checks passed. Maximum absolute difference over "
          f"{reference.size} fidelities = {error:.3g}.")


if __name__ == "__main__":
    main()
