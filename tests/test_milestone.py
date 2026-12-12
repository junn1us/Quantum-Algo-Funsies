import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from src.estimators import estimate_amplitude, exact_amplitude, exact_quantum_moments, quantum_moments, sample_amplitude
from src.objective import (G, PROBABILITIES, SCENARIOS, classical_estimator,
                           expected_objective, gradient_values, objective, true_mean, true_variance)
from src.optimizers import optimize
from src.quantum_oracle import build_mean_oracle, build_second_moment_oracle, encode_probabilities


@pytest.mark.parametrize("x", [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2])
def test_scenario_moments_and_exact_circuits(x):
    values = gradient_values(x)
    assert np.mean([objective(x, *scenario) for scenario in SCENARIOS]) == pytest.approx(expected_objective(x))
    assert np.dot(PROBABILITIES, values) == pytest.approx(true_mean(x))
    assert np.var(values) == pytest.approx(true_variance(x))
    assert exact_quantum_moments(x) == pytest.approx((true_mean(x), true_variance(x)), abs=1e-12)
    assert exact_amplitude(build_second_moment_oracle(x)) == pytest.approx(np.mean(values**2) / G**2)


def test_scenario_encoding_order_and_bounds():
    values = np.array([0.0, 0.25, 0.75, 1.0])
    state = Statevector.from_instruction(encode_probabilities(values))
    assert np.abs(state.data[4:])**2 == pytest.approx(values / 4)
    for bad in ([0, 1], [0, 0, 0, np.nan], [0, 0, 0, 1.1]):
        with pytest.raises(ValueError):
            encode_probabilities(bad)
    for x in (-2.01, 2.01, np.nan):
        with pytest.raises(ValueError):
            build_mean_oracle(x)


def test_reference_point_and_sampling():
    assert gradient_values(0.5) == pytest.approx([-0.875, -0.375, -0.375, 0.125])
    assert expected_objective(0.5) == pytest.approx(0.140625)
    circuit = build_mean_oracle(0.5)
    assert exact_amplitude(circuit) == pytest.approx(0.4765625)
    assert sample_amplitude(circuit, shots=4096, seed=7) == pytest.approx(0.4765625, abs=0.04)
    assert sample_amplitude(circuit, shots=128, seed=7) == sample_amplitude(circuit, shots=128, seed=7)


def test_iqae_and_moment_accounting():
    details = estimate_amplitude(build_mean_oracle(0.5), epsilon=0.05, shots=128, seed=42)
    assert details["confidence_interval"][0] <= 0.4765625 <= details["confidence_interval"][1]
    assert details["shots"] == details["circuit_executions"] * 128
    assert details["state_preparation_calls"] == details["shots"] + 2 * details["grover_queries"]
    moments = quantum_moments(0.5, epsilon=0.05, shots=128, seed=42)
    assert moments["raw_variance"] == pytest.approx(moments["second_moment"] - moments["mean"]**2)
    assert moments["variance"] == max(0, moments["raw_variance"])


def test_classical_estimator_and_projected_optimization():
    assert np.isnan(classical_estimator(0, 1, np.random.default_rng(42))[1])
    with pytest.raises(ValueError):
        classical_estimator(0, 0, np.random.default_rng(42))
    history = optimize(1.9, iterations=10, learning_rate=1.0, seed=1)
    assert all(-2 <= row["next_x"] <= 2 for row in history)
    assert history == optimize(1.9, iterations=10, learning_rate=1.0, seed=1)
    adapted = optimize(0.5, iterations=2, variance_weight=1, seed=1)
    assert adapted[1]["learning_rate"] < adapted[0]["learning_rate"]
    quantum = optimize(0.5, method="quantum", iterations=1, epsilon=0.05, shots=128)
    assert quantum[0]["next_x"] == pytest.approx(np.clip(0.5 - 0.1 * quantum[0]["mean"], -2, 2))
    with pytest.raises(ValueError):
        optimize(0, method="unknown")
