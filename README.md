# Ruling out a hidden entangled partner

Numerical material for the paper by Chithra Raj, Michał Studziński, and Sergii Strelchuk.

The [reference results](results/) include the curves for all three figures and the checks reported in Sec. VI. The two exclusion plots are independent redrawings of the analytical curves. The survival plot uses the paper's plotting routine.

## Reproduce the results

The reference run used Python 3.9.6, NumPy 2.0.2 and Matplotlib 3.9.4. Use a fresh directory for each run. From this checkout on macOS or Linux, run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python exclusion.py --output-dir reproduction
.venv/bin/python plot_exclusion.py --output-dir reproduction
.venv/bin/python reproduce_survival.py --output-dir reproduction
```

All inputs are computed locally. The scripts need no TeX installation, manuscript files or external data. The CSV writers protect existing results. The plotting script replaces its two PDFs in the selected directory.

## Figures and checks

* **Figure 1** — [Pure partners](results/pure_exclusion.pdf). The [thresholds](results/thresholds.csv) apply for N ≥ 3. The [error curves](results/pure_error.csv) use the two Schmidt weights x and 1 − x. The case N = 2 uses the binary formula. Each critical weight is included in the sampling grid.
* **Figure 2** — [Information and error](results/information.pdf). The [curves](results/information.csv) use uniform priors and base-two logarithms. For the [pretty bad measurement points](results/pbm.csv), the qubit pretty good measurement succeeds with probability α and the exclusion error is (1 − α)/(N − 1). The spin-sector calculation is checked against computational-basis matrices for N = 2 through 6.
* **Figure 3** — [Joint Bell infidelity](results/fig_survival_v3.pdf). The [full data](results/survival_values.csv) cover N = 3 through 300. See also the [selected values](results/survival_table.csv) and [numerical report](results/numerical_report.txt). The boundary choice sets all free coefficients to zero. The optimized coefficients solve the stationarity equations by bisection. The averaged effects use a uniform average over triples. All three columns use global Lüders instruments. Sampling a triple and then measuring it gives the constant survival probability 0.702086449518210, even though its effects agree with the averaged measurement.

For N = 3 through 6, the survival program constructs the effects in the computational basis, checks positivity, completeness and exact exclusion, and compares a direct Bell contraction with the scalar fidelity. It also checks the averaged effect against the explicit three-port construction. The report gives absolute matrix residuals and the relative stationarity residual. Floating-point residuals can vary across platforms. The asymptotic statements are proved in the paper.
