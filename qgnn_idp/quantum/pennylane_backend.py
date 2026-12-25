"""Backend PennyLane (Seção 7.4.2): o mesmo circuito como QNode com gradiente por
parameter shift, integrado ao autograd do PyTorch. Usado para validar o simulador e como
ponto de troca para hardware real (basta trocar o `device`).

Q_ij = |<0| E(x_i)† U(θ) E(x_j) |0>|² = probabilidade de medir |0…0>.
"""
from __future__ import annotations

import pennylane as qml
import torch

from .simulator import ring


def make_qnode(n_qubits: int, n_layers: int, device: str = "default.qubit",
               diff_method: str = "parameter-shift", shots=None):
    dev = qml.device(device, wires=n_qubits, shots=shots)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def circuit(ai, aj, theta):
        for k in range(n_qubits):
            qml.RY(aj[k], wires=k)                    # E(x_j)
        for l in range(n_layers):                     # U(θ)
            for k in range(n_qubits):
                qml.RY(theta[l, k, 0], wires=k)
                qml.RZ(theta[l, k, 1], wires=k)
            for c, t in ring(n_qubits):
                qml.CNOT(wires=[c, t])
        for k in range(n_qubits):
            qml.RY(-ai[k], wires=k)                   # E(x_i)†
        return qml.probs(wires=range(n_qubits))

    def q_value(ai: torch.Tensor, aj: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return circuit(ai, aj, theta)[0]

    return q_value
