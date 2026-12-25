"""Extensão exploratória: atenção de inspiração quântica (Seções 6.9 e 7.4).

Para cada par candidato (i, j):
    Q_ij = |<ψ_i| U(θ) |ψ_j>|²                     (Eq. 6.6)
    A_ij = λ α_ij + (1 − λ) Q_ij                    (Eq. 6.7)
Os embeddings reduzidos (d -> n_qubits) parametrizam a codificação (angle ou amplitude).
"""
from __future__ import annotations

import math
import torch
from torch import nn

from .simulator import ansatz_unitary, angle_encode, amplitude_encode, overlap_matrix


class QuantumAttention(nn.Module):
    def __init__(self, in_dim: int, n_qubits: int = 4, n_layers: int = 2, encoding: str = "angle"):
        super().__init__()
        self.n, self.encoding = n_qubits, encoding
        red = n_qubits if encoding == "angle" else 2 ** n_qubits
        self.reduce = nn.Linear(in_dim, red)
        self.theta = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 2))

    def angles(self, h: torch.Tensor) -> torch.Tensor:
        return math.pi * torch.tanh(self.reduce(h))

    def states(self, h: torch.Tensor) -> torch.Tensor:
        if self.encoding == "angle":
            return angle_encode(self.angles(h))
        return amplitude_encode(self.reduce(h), self.n)

    def forward(self, h_act: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        psi = self.states(h_act)
        U = ansatz_unitary(self.theta, self.n)
        Q = overlap_matrix(psi, U)
        return Q[cand[0], cand[1]]


class ClassicalBilinearAttention(nn.Module):
    """Controle clássico da extensão quântica (BIL-IDP): a mesma projeção linear d -> k e um termo
    bilinear k x k no lugar do circuito. Com k = 4 tem 276 parâmetros, como a extensão quântica
    padrão (260 da projeção + 16 do termo; no circuito, 16 ângulos de rotação).

        C_ij = sigmoid( x_i^T B x_j ),   x = tanh(W h)   ->   C_ij em (0, 1), como Q_ij
    """

    def __init__(self, in_dim: int, k: int = 4):
        super().__init__()
        self.reduce = nn.Linear(in_dim, k)
        self.B = nn.Parameter(0.1 * torch.randn(k, k))

    def forward(self, h_act: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.reduce(h_act))
        return torch.sigmoid(((x[cand[0]] @ self.B) * x[cand[1]]).sum(-1))
