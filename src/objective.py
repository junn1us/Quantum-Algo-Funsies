"""The four-scenario nonconvex stochastic objective and classical baseline."""

from itertools import product

import numpy as np

G = 8.0
SCENARIOS = np.array(list(product([-0.5, 0.5], [-0.25, 0.25])))
PROBABILITIES = np.full(4, 0.25)


def objective(x, xi, zeta):
    return 0.25 * (x**2 - 1)**2 + 0.5 * xi * x**2 + zeta * x


def expected_objective(x):
    return 0.25 * (x**2 - 1)**2


def gradient(x, xi, zeta):
    return x**3 - x + xi * x + zeta


def gradient_values(x):
    return np.array([gradient(x, xi, zeta) for xi, zeta in SCENARIOS])


def true_mean(x):
    return x**3 - x


def true_variance(x):
    return 0.25 * x**2 + 0.0625


def classical_estimator(x, batch_size, rng):
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    samples = rng.choice(gradient_values(x), size=batch_size, p=PROBABILITIES)
    return float(np.mean(samples)), float(np.var(samples, ddof=1)) if batch_size > 1 else np.nan
