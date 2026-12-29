#Before using real quantum hardware, always test circuit on a simulator. 
#A simulator runs the circuit on a classical computer and helps you confirm that the circuit structure and measurement logic are correct
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

# Create a one-qubit circuit
qc = QuantumCircuit(1)
qc.h(0)
qc.measure_all()

# Run the circuit on a simulator
simulator = AerSimulator()
job = simulator.run(qc, shots=1024)
result = job.result()
counts = result.get_counts()

print(counts)
