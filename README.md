# Quantum-Algo-Funsies
Stochastically descending into quantum madness, indeed.

## Milestone: a hybrid stochastic optimizer

Projects 1–5 implement a one-dimensional benchmark, classical sampling, a
three-qubit lookup oracle, iterative quantum amplitude estimation (IQAE), and
projected classical/quantum SGD. This is a simulator experiment, **not** a
demonstration of quantum speedup. Projects 6–9, multidimensional gradients and
coherent quantum arithmetic remain future work.

For x in [-2, 2], the four equally likely independent scenarios are
xi = ±0.5 and zeta = ±0.25:

```
F(x; xi, zeta) = (x² - 1)²/4 + xi*x²/2 + zeta*x
g(x; xi, zeta) = x³ - x + xi*x + zeta
E[F] = (x² - 1)²/4
E[g] = x³ - x
Var[g] = x²/4 + 1/16
```

The minima of E[F] are ±1 and 0 is a local maximum. The oracle prepares
uniform scenario qubits (q1 = xi, q0 = zeta) and rotates ancilla q2 with
probability `(g + 8)/16` or `g²/64`. The mean and second moment use separate
circuits. At x = 0.5, the four gradients are -0.875, -0.375, -0.375, 0.125;
their mean is -0.375, second moment 0.265625 and variance 0.125. The
corresponding amplitudes are 0.4765625 and 0.004150390625.

## Setup and checks

Python 3.12 is tested. No quantum hardware is required.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Experiments

Run commands from the repository root. Results other than the landscape are
CSV on standard output, so they can be saved and analyzed separately:

```sh
python -m src.experiments landscape --output landscape.png
python -m src.experiments oracle --x 0.5
python -m src.experiments estimation --x 0.5 --repetitions 30 \
  --batch-size 64 --epsilon 0.02 --shots 256 --seed 42 > estimates.csv
python -m src.experiments optimization --method classical --x 0.3 --iterations 30
python -m src.experiments optimization --method quantum --x 0.3 --iterations 30 \
  --epsilon 0.02 --shots 256 --seed 42
```

Try x values -1.5, -1, -0.5, 0, 0.5, 1, 1.5; batches 16, 64, 256,
1024; tolerances 0.05, 0.02, 0.01, 0.005; and shots 128, 256, 512,
1024. The estimation CSV contains per-repetition signed errors: their average
and root-mean-square give bias and RMSE. Plot those against the appropriate
budget and compute interval coverage from `variance_covered`. The quantum
variance interval combines two IQAE confidence intervals with a union bound;
it can extend below zero. The CSV deliberately reports the *raw* variance
estimate, which can also be negative. `quantum_moments` additionally returns
the clipped estimate.

Reported costs distinguish classical samples, circuit executions (IQAE
rounds), measurement shots, Grover applications, and state-preparation plus
inverse-state-preparation calls (`shots + 2 * grover_queries`). Oracle depth
is the **untranspiled base preparation circuit** depth, not the amplified
circuit or hardware depth. Timings are local simulator wall time and do not
represent quantum hardware performance; oracle construction and classical
precomputation are not free. Small epsilon refers to amplitude, so mean and
second-moment error scales are multiplied by 16 and 64 respectively.

The optimizer CSV records each pre-update iterate, its objective, estimated
and analytical moments, step size and projected next iterate. Compare
initializations including x=0 using independent seeds, objective gaps and
gradient norms; a noisy escape from 0 is not evidence of quantum tunneling.
The optional `--variance-weight 1` uses the experimental step
`learning_rate / (sqrt(k+1) * sqrt(1 + weight*variance))`. It estimates
variance for both methods and clips the quantum estimate only for the step.
It is a heuristic, not a proven optimal update.

For direct sampling use `sample_amplitude(build_mean_oracle(x), shots, seed)`;
`exact_quantum_moments(x)` uses statevectors solely to validate the circuit.
The IQAE estimator and optimizer expose `epsilon`, `shots` and seed arguments
for reproducible investigations. The per-scenario lookup rotations are built
classically at every x; they do not implement a general coherent gradient
arithmetic oracle.
