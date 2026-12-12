from math import floor, pi, sqrt

from qiskit import QuantumCircuit

# helpers
def optimal_k(n):
    return floor(pi / 4 * sqrt(2 ** n))

def mcz(qc, qubits):
    *controls, target = qubits
    qc.h(target)
    qc.mcx(controls, target)
    qc.h(target)

def oracle(qc, n, target):
    zeroBits = [i for i in range(n) if not (target >> i) & 1]
    if zeroBits: qc.x(zeroBits)
    mcz(qc, list(range(n)))
    if zeroBits: qc.x(zeroBits)

def diffuser(qc, n):
    qc.h(range(n))
    qc.x(range(n))
    mcz(qc, list(range(n)))
    qc.x(range(n))
    qc.h(range(n))

# n: number of bits, target: bit string we want to find, k: number of times to run oracle and diffuser
# For k, if you want the optimal number of loops just leave k as None
# I only have the option to change it so that we can see how the accuracy changes as we change k
# and we set it to 1 to test if the current ram can even hold n many cubits
def groverCircuit(n, target, k=None):
    if n < 2:
        raise ValueError("need at least 2 qubits")
    if k is None:
        k = optimal_k(n)

    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(k):
        oracle(qc, n, target)
        diffuser(qc, n)
    qc.measure_all()
    return qc