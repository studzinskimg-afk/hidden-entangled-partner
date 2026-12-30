# PrettyBadMMts v14 numerical results

This archive contains the 13 numerical checks and the figure script from v14.
Run the commands from the directory containing this file. Use a Python 3
environment with NumPy, SymPy and Matplotlib. The original calculations
and figures can be run independently of LaTeX.

## Regenerate the four figures

The supplied `checks/second_round.csv` contains the data for 5 through 400
ports. To use it directly, run

```sh
python3 -m pip install -r requirements.txt
python3 plot_figures.py
```

The script produces the three data figures for the manuscript and one
for the companion note. The schematic in the manuscript is drawn in LaTeX.

## Run the calculations

The reference output is in `checks/results.txt`. The last calculation
regenerates the CSV using four processes. To preserve the supplied data,
write the output to a separate file as shown here.

```sh
python3 checks/check_qubit.py
python3 checks/check_channels.py
python3 checks/check_seed.py
python3 checks/check_local.py
python3 checks/check_baselines.py
python3 checks/check_reuse.py
python3 checks/check_forgotten.py
python3 checks/check_second_fidelity.py
python3 checks/check_contraction.py
python3 checks/check_access.py
python3 checks/check_second_pbt.py
python3 checks/check_asymptotics.py
python3 checks/check_sampled_pbt.py > second_round_recomputed.csv
```

The scripts check finite examples. The manuscript contains the proofs for
arbitrary dimensions and port counts. The following descriptions refer to
scripts in `checks/`.

## Access and preservation

- `check_qubit.py` evaluates the qubit spin sectors through 300 ports and compares the different measurements. The column "capped" belongs to the note on information and predictability.
- `check_channels.py` checks the channel, fidelity and qubit spin formulas using matrices for two to six ports.
- `check_seed.py` verifies the three port effects of the appendix on the leading coefficient and their marginals in dimensions 3 through 6 in rational arithmetic.
- `check_access.py` compares embedded effects for each subset size in small qubit and qutrit examples, checks the triple weights through 300 ports and verifies the threshold shown in the fixed POVM panel of the joint infidelity figure. The curve is the achievable loss for the fixed POVM. The finite optimum in the corollary on the number of accessible ports permits other POVMs.

## Exclusion with few ports and local measurements

- `check_local.py` covers the lemma that two ports never suffice and the appendix on local exclusion protocols. It checks the matrix element used in the lemma for random operators, the permutation moments of the twirling lemma in exact fractions (these are the entries of the table of moments), a direct twirl for four qubit ports, the matrix of the two-way qutrit protocol and its refinements, and the separability witness for three qubit ports. It also shows in exact arithmetic that the three qubit port effects and their partial transposes on C have the same spectrum, which is the statement on positive partial transpose in the theorem on local measurements.

## Channel programming

- `check_baselines.py` computes the three signed weights of the table of weights (symmetric exact exclusion, the inverse depolarizing map, a uniformly random port) and checks the excess reconstruction weight for both a random port and the symmetrized computational-basis measurement.

## Second round

- `check_reuse.py` constructs symmetric exact measurements by averaging the three port effects of the appendix on the leading coefficient. It checks the second round marginal by two routes, using the retained map and by directly tracing the postmeasurement state. It tests the common positive contribution in the proposition on the impossibility of exact reuse for every ordered pair of different ports in the five examples. The reported block amplitude includes the Bell vector factor of one over the square root of the dimension. The reported weight multiplies the same rank one projector in a positive lower bound on each conditional marginal. Divide it by the square of the dimension to obtain a lower bound on the conditional average overlap.
- `check_forgotten.py` traces out the discarded registers after a uniformly sampled qubit triple, averaging the unnormalized conditional states over the unobserved triple. For each ordered pair of distinct ports from three through seven ports, it checks the common positive component in the corollary on forgetting the sampled subset. It also checks the eigenvalue lower bound for four through seven ports used in the appendix on the cost of forgetting the triple.
- `check_contraction.py` compares direct Bell projection with the reduced state formula for the conditional average Bell overlap in the proof of that proposition. It uses complex matrices to test basis conventions and conditional normalization independently of the symmetry argument.
- `check_second_fidelity.py` tests the two-sided bound on the second round Bell overlap for five qubit ports. It covers 13 values of the free parameter, including the endpoints, the optimal measurement and the average over triples. For each value it checks all five first outcomes and all four choices of a surviving triple for the second measurement.
- `check_second_pbt.py` computes the entanglement fidelity of a second round of standard PBT on the retained qubit pairs (table and figure of the subsection on standard teleportation on the retained pairs). Dense matrices and the spin sector reduction agree for four to eight ports. The script prints the table entries, including the sampled three port measurement through ten ports, and the scaled differences up to 400 ports. It also checks the decomposition into the marginal and commutator contributions and prints both scaled terms.
- `check_asymptotics.py` uses SymPy for the exact three-port partial trace and for an example illustrating the distinction between a PPT construction and a PPT requirement. It checks the first four PGM moments with dense matrices and the first-effect expansion on spin sectors up to 800 ports.
- `check_sampled_pbt.py` compares the sampled-protocol spin calculation with dense matrices through ten ports and evaluates all five columns for each integer from 5 to 400. The file `second_round.csv` records the data. Its last four columns use N as the scaling variable. The asymptotic theorem and figure use n = N - 1, the number of retained pairs. The unscaled data are identical. The dense tests can require several hundred MB of memory. The complete scan uses four processes.
