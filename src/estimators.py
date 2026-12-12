"""Statevector, sampling, and iterative amplitude estimation of moments."""

import numpy as np
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation

from .objective import G
from .quantum_oracle import build_mean_oracle, build_second_moment_oracle


def exact_amplitude(circuit):
    return float(Statevector.from_instruction(circuit).probabilities([2])[1])


def exact_quantum_moments(x):
    mean = 2 * G * exact_amplitude(build_mean_oracle(x)) - G
    second_moment = G**2 * exact_amplitude(build_second_moment_oracle(x))
    return mean, second_moment - mean**2


def sample_amplitude(circuit, shots=1024, seed=42):
    if not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be a positive integer")
    measured = circuit.copy()
    measured.measure_all()
    result = StatevectorSampler(default_shots=shots, seed=seed).run([measured]).result()
    counts = result[0].data.meas.get_counts()
    # The leftmost bit is the measured ancilla (qubit 2).
    return sum(count for bits, count in counts.items() if bits[0] == "1") / shots


def estimate_amplitude(circuit, epsilon=0.01, alpha=0.05, shots=1024, seed=42):
    if not 0 < epsilon <= 0.5 or not 0 < alpha < 1:
        raise ValueError("epsilon must be in (0, 0.5] and alpha in (0, 1)")
    if not isinstance(shots, int) or shots < 1:
        raise ValueError("shots must be a positive integer")
    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    problem = EstimationProblem(state_preparation=circuit, objective_qubits=[2])
    algorithm = IterativeAmplitudeEstimation(epsilon_target=epsilon, alpha=alpha, sampler=sampler)
    result = algorithm.estimate(problem)
    return {
        "amplitude": result.estimation,
        "confidence_interval": tuple(result.confidence_interval),
        "grover_queries": result.num_oracle_queries,
        "circuit_executions": len(result.powers) - 1,
        "shots": shots * (len(result.powers) - 1),
        "state_preparation_calls": shots * (len(result.powers) - 1) + 2 * result.num_oracle_queries,
    }


def quantum_mean(x, seed=42, **options):
    result = estimate_amplitude(build_mean_oracle(x), seed=seed, **options)
    return 2 * G * result["amplitude"] - G


def quantum_moments(x, seed=42, epsilon=0.01, alpha=0.05, shots=1024):
    mean_result = estimate_amplitude(build_mean_oracle(x), epsilon, alpha / 2, shots, seed)
    second_result = estimate_amplitude(build_second_moment_oracle(x), epsilon, alpha / 2, shots, seed + 1)
    mean = 2 * G * mean_result["amplitude"] - G
    second_moment = G**2 * second_result["amplitude"]
    raw_variance = second_moment - mean**2
    return {
        "mean": mean,
        "second_moment": second_moment,
        "raw_variance": raw_variance,
        "variance": max(0.0, raw_variance),
        "mean_details": mean_result,
        "second_moment_details": second_result,
    }
