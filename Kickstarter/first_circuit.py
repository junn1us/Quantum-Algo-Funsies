# Circuit uses one qubit
# Applies a Hadamart gate, transforms initial state |0> into an equal superposition of |o> and |1>
from qiskit import QuantumCircuit

# Create quantum circuit with one qubit
qc = QuantumCircuit(1)

# Apply Hadamard gate to create superposition
qc.h(0)

# Add measurement operations to all qubits
qc.measure_all()

# Draw the circuit
qc.draw("mpl")
