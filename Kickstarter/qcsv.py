import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

theta, phi = np.deg2rad([90, 270])
qc = QuantumCircuit(1)
qc.ry(theta, 0)
# Relative phase on the |1> amplitude
qc.p(phi, 0)  
state = Statevector.from_instruction(qc)
print("Prepared state:", state.data)

measurement = qc.copy()
# Direct Z-basis measurement needs no basis rotation
print("P(0), P(1):", Statevector.from_instruction(measurement).probabilities())
