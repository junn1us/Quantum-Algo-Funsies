"""Small reproducible experiments; run with ``python -m src.experiments``."""

import argparse
import csv
import sys
import time

import numpy as np

from .estimators import exact_quantum_moments, quantum_moments
from .objective import G, SCENARIOS, classical_estimator, expected_objective, objective, true_mean, true_variance
from .optimizers import optimize
from .quantum_oracle import build_mean_oracle, build_second_moment_oracle


def write_rows(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def landscape(path):
    import matplotlib.pyplot as plt

    x = np.linspace(-2, 2, 401)
    for xi, zeta in SCENARIOS:
        plt.plot(x, objective(x, xi, zeta), alpha=0.6, label=f"xi={xi}, zeta={zeta}")
    plt.plot(x, expected_objective(x), "k--", linewidth=2, label="Expected")
    plt.xlabel("x")
    plt.ylabel("Objective")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def estimation(x, repetitions, batch_size, epsilon, shots, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for repetition in range(repetitions):
        start = time.perf_counter()
        mean, variance = classical_estimator(x, batch_size, rng)
        elapsed = time.perf_counter() - start
        rows.append(dict(method="classical", repetition=repetition, x=x, mean=mean,
                         variance=variance, mean_error=mean - true_mean(x),
                         variance_error=variance - true_variance(x), variance_ci_low="",
                         variance_ci_high="", variance_covered="", seconds=elapsed,
                         classical_samples=batch_size, circuit_executions=0, shots=0,
                         grover_queries=0, state_preparation_calls=0, oracle_depth=0))
        start = time.perf_counter()
        result = quantum_moments(x, seed=seed + 2 * repetition, epsilon=epsilon, shots=shots)
        elapsed = time.perf_counter() - start
        details = (result["mean_details"], result["second_moment_details"])
        mean_low, mean_high = (2 * G * a - G for a in details[0]["confidence_interval"])
        second_low, second_high = (G**2 * a for a in details[1]["confidence_interval"])
        min_square = 0 if mean_low <= 0 <= mean_high else min(mean_low**2, mean_high**2)
        variance_low = second_low - max(mean_low**2, mean_high**2)
        variance_high = second_high - min_square
        rows.append(dict(method="quantum", repetition=repetition, x=x, mean=result["mean"],
                         variance=result["raw_variance"], mean_error=result["mean"] - true_mean(x),
                         variance_error=result["raw_variance"] - true_variance(x),
                         variance_ci_low=variance_low, variance_ci_high=variance_high,
                         variance_covered=variance_low <= true_variance(x) <= variance_high, seconds=elapsed,
                         classical_samples=0,
                         circuit_executions=sum(d["circuit_executions"] for d in details),
                         shots=sum(d["shots"] for d in details),
                         grover_queries=sum(d["grover_queries"] for d in details),
                         state_preparation_calls=sum(d["state_preparation_calls"] for d in details),
                         oracle_depth=max(build_mean_oracle(x).depth(), build_second_moment_oracle(x).depth())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("landscape", "oracle", "estimation", "optimization"))
    parser.add_argument("--x", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--variance-weight", type=float, default=0)
    parser.add_argument("--method", choices=("classical", "quantum"), default="classical")
    parser.add_argument("--output", default="landscape.png")
    args = parser.parse_args()
    if args.experiment == "landscape":
        landscape(args.output)
    elif args.experiment == "oracle":
        mean, variance = exact_quantum_moments(args.x)
        write_rows([dict(x=args.x, mean=mean, true_mean=true_mean(args.x),
                         variance=variance, true_variance=true_variance(args.x))])
    elif args.experiment == "estimation":
        if args.repetitions < 1:
            parser.error("--repetitions must be positive")
        write_rows(estimation(args.x, args.repetitions, args.batch_size, args.epsilon, args.shots, args.seed))
    else:
        history = optimize(args.x, method=args.method, iterations=args.iterations,
                           learning_rate=args.learning_rate, batch_size=args.batch_size,
                           seed=args.seed, epsilon=args.epsilon, shots=args.shots,
                           variance_weight=args.variance_weight)
        if history:
            write_rows(history)


if __name__ == "__main__":
    main()
