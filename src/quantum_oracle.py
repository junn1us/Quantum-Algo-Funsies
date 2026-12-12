"""Scenario-controlled rotations for gradient moments."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate

from .objective import G, gradient_values


def encode_probabilities(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("Expected four finite probabilities.")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("Probabilities must lie in [0, 1].")
    circuit = QuantumCircuit(3)
    circuit.h([0, 1])
    for j, probability in enumerate(values):
        # Qiskit basis indices are little-endian: q1 is xi, q0 is zeta.
        for qubit in (0, 1):
            if not (j & (1 << qubit)):
                circuit.x(qubit)
        theta = 2 * np.arcsin(np.sqrt(probability))
        circuit.append(RYGate(theta).control(2), [0, 1, 2])
        for qubit in (0, 1):
            if not (j & (1 << qubit)):
                circuit.x(qubit)
    return circuit


def _values(x):
    if not np.isscalar(x) or not np.isfinite(x) or not -2 <= x <= 2:
        raise ValueError("x must be finite and in [-2, 2].")
    return gradient_values(x)


def build_mean_oracle(x):
    return encode_probabilities((_values(x) + G) / (2 * G))


def build_second_moment_oracle(x):
    return encode_probabilities(_values(x)**2 / G**2)
