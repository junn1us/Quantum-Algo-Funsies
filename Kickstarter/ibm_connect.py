from qiskit_ibm_runtime import QiskitRuntimeService

# Run this once in a trusted personal environment.
# Replace the placeholders with your own IBM Quantum Platform credentials.
QiskitRuntimeService.save_account(
    token="YOUR_IBM_CLOUD_API_KEY",
    instance="YOUR_IBM_QUANTUM_INSTANCE_CRN",
    set_as_default=True,
    overwrite=True
)

# Later, load the saved default account like this:
service = QiskitRuntimeService()
print("IBM Quantum service loaded successfully.")
