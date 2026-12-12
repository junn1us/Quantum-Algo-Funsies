"""Projected classical and hybrid stochastic gradient descent."""

import numpy as np

from .estimators import quantum_mean, quantum_moments
from .objective import classical_estimator, expected_objective, true_mean, true_variance


def optimize(x0, method="classical", iterations=30, learning_rate=0.1,
             batch_size=32, seed=42, epsilon=0.01, shots=1024,
             variance_weight=0.0):
    if method not in ("classical", "quantum"):
        raise ValueError("method must be 'classical' or 'quantum'")
    if not np.isfinite(x0) or not -2 <= x0 <= 2:
        raise ValueError("x0 must be finite and in [-2, 2]")
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not np.isfinite(variance_weight) or variance_weight < 0:
        raise ValueError("variance_weight must be nonnegative and finite")
    if variance_weight and method == "classical" and batch_size < 2:
        raise ValueError("variance adaptation requires at least two classical samples")

    rng = np.random.default_rng(seed)
    x = float(x0)
    history = []
    for k in range(iterations):
        if method == "classical":
            mean, variance = classical_estimator(x, batch_size, rng)
        else:
            iteration_seed = int(rng.integers(0, 2**31 - 1))
            if variance_weight:
                moments = quantum_moments(x, seed=iteration_seed, epsilon=epsilon, shots=shots)
                mean, variance = moments["mean"], moments["variance"]
            else:
                mean = quantum_mean(x, seed=iteration_seed, epsilon=epsilon, shots=shots)
                variance = np.nan
        step = learning_rate
        if variance_weight:
            step /= np.sqrt(k + 1) * np.sqrt(1 + variance_weight * variance)
        next_x = float(np.clip(x - step * mean, -2, 2))
        history.append({
            "iteration": k, "x": x, "objective": float(expected_objective(x)),
            "mean": float(mean), "variance": float(variance),
            "true_mean": float(true_mean(x)), "true_variance": float(true_variance(x)),
            "learning_rate": float(step), "next_x": next_x,
        })
        x = next_x
    return history
