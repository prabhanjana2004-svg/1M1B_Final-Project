import numpy as np
from qiskit.visualization import plot_histogram
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

N_QUBITS = 3
SHOTS = 1024

def oracle(target):
    """Flip the sign of the target state only."""
    qc = QuantumCircuit(3)
    # Qiskit counts qubits from the right, so reverse the string
    zeros = [i for i, bit in enumerate(reversed(target)) if bit == "0"]
    if zeros: qc.x(zeros)
    qc.h(2); qc.ccx(0, 1, 2); qc.h(2)   # H + Toffoli + H = CCZ
    if zeros: qc.x(zeros)
    return qc

def diffuser():
    """Reflect all amplitudes about their average."""
    qc = QuantumCircuit(3)
    qc.h(range(3)); qc.x(range(3))
    qc.h(2); qc.ccx(0, 1, 2); qc.h(2)
    qc.x(range(3)); qc.h(range(3))
    return qc

def grover(target, iterations):
    qc = QuantumCircuit(3, 3)
    qc.h(range(3))                      # equal superposition
    for _ in range(iterations):
        qc.compose(oracle(target), inplace=True)
        qc.compose(diffuser(), inplace=True)
    qc.measure(range(3), range(3))
    return qc

def run(qc, sim):
    compiled = transpile(qc, sim, optimization_level=0)
    return sim.run(compiled, shots=SHOTS, seed_simulator=42).result().get_counts()

# Test 1: search for 101 with 2 iterations
ideal = AerSimulator()
qc = grover("101", 2)
print(qc.draw())
counts = run(qc, ideal)
print(counts)
plot_histogram(counts, title="Target 101, 2 iterations").savefig("histogram_101.png", bbox_inches="tight")

# Test 2: every possible target
for n in range(8):
    target = format(n, "03b")
    c = run(grover(target, 2), ideal)
    print(target, "-> most frequent:", max(c, key=c.get), " success:", round(c.get(target, 0)/SHOTS, 3))

# Test 3: effect of the number of iterations
for k in range(5):
    c = run(grover("101", k), ideal)
    theory = np.sin((2*k+1)*np.arcsin(1/np.sqrt(8)))**2
    print(k, "measured:", round(c.get("101", 0)/SHOTS, 3), "theory:", round(theory, 3))

# Test 4: add simple gate noise (assumed error rates, not from real hardware)
nm = NoiseModel()
nm.add_all_qubit_quantum_error(depolarizing_error(0.001, 1), ["h", "x", "t", "tdg"])
nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
noisy = AerSimulator(noise_model=nm)
qc = transpile(grover("101", 2), basis_gates=["h", "x", "t", "tdg", "cx"], optimization_level=0)
c = noisy.run(qc, shots=SHOTS, seed_simulator=42).result().get_counts()
print(c, "success:", round(c.get("101", 0)/SHOTS, 3))
plot_histogram(c, title="With noise").savefig("histogram_noisy.png", bbox_inches="tight")
