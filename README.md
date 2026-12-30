# Exact state exclusion and entanglement reuse in port-based teleportation

Numerical material for the paper by Chithra Raj, Michał Studziński, and Sergii Strelchuk.

**Code and data by Sergii Strelchuk.** Sergii wrote the 13 [numerical checks](checks/) and the [plotting script](plot_figures.py). He also supplied the [reference output](checks/results.txt), the [second-round fidelities](checks/second_round.csv), and the [guide to the individual calculations](NUMERICAL_CHECKS.md). These files are reproduced unchanged. We added [verify.py](verify.py) to run the checks together and compare the results with his data.

## Reproduce the results

With Python 3, NumPy, SymPy, and Matplotlib, the calculations and plots run independently of LaTeX. On macOS or Linux, use

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python plot_figures.py
.venv/bin/python verify.py
```

The plotting script reads the supplied CSV and writes the PDFs next to the script. It also produces `fig_information_v14.pdf` for a separate note. The [original plots for Figures 2–4](figures/) are kept separately. Figure 1 is a schematic drawn in LaTeX.

The full check recomputes all five fidelities for each port count from 5 to 400 and compares them with the reference values to an absolute tolerance of $2\times10^{-11}$. It leaves the supplied files unchanged. Keep Python assertions enabled. The last calculation uses four processes and the dense matrix checks can require several hundred MB of memory.

We tested these commands with Python 3.9.6, NumPy 2.0.2, Matplotlib 3.9.4 and SymPy 1.14.0, and with Python 3.13.13, NumPy 2.6.0, Matplotlib 3.11.2 and SymPy 1.14.0.

## Figures and tables

| Paper | Calculation |
| --- | --- |
| [Figure 2](figures/fig_pure_phase_v14.pdf) | Minimum exclusion error for a pure state, evaluated in [plot_figures.py](plot_figures.py) |
| [Figure 3](figures/fig_joint_v14.pdf) | Joint infidelity and the number of accessible ports, checked in [check_qubit.py](checks/check_qubit.py) and [check_access.py](checks/check_access.py) |
| [Figure 4](figures/fig_second_round_v14.pdf) and Table III | Second-round teleportation fidelities from [check_second_pbt.py](checks/check_second_pbt.py) and [check_sampled_pbt.py](checks/check_sampled_pbt.py) |
| Table II | Signed weights for channel programming from [check_baselines.py](checks/check_baselines.py) |
| Table IV | Permutation averages from [check_local.py](checks/check_local.py) |

In [second_round.csv](checks/second_round.csv), $N$ counts the initial ports. The next five columns give the unscaled fidelities in the order of Table III. The last four columns use $N$ for scaling. Figure 4(a) uses the raw fidelities and multiplies the gain by $n^2$, where $n=N-1$ is the number of retained pairs.

The verification script also checks two changes in the ordering of the fidelities over this range. After a sampled triple, using only the untouched pairs first outperforms using all retained pairs at $N=9$. Both global measurements first outperform the fresh-pair reference at $N=10$.

For the earlier manuscript *Ruling out a hidden entangled partner*, see the [archived code and results](archive/main26v4/).
