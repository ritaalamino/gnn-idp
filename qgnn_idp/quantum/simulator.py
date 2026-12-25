"""Simulador de vetor de estado diferenciável em PyTorch (Seção 7.4.1).

Convenção de qubits igual à do PennyLane: o fio 0 é o bit mais significativo.
O gradiente vem por autodiferenciação, que no simulador é exato e coincide com a regra de
parameter shift (verificado em tests/test_quantum.py contra o PennyLane).
"""
from __future__ import annotations

import math
import torch

CDTYPE = torch.complex64


def ry(t: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s]), torch.stack([s, c])]).to(CDTYPE)


def rz(t: torch.Tensor) -> torch.Tensor:
    e = torch.exp(-0.5j * t.to(CDTYPE))
    z = torch.zeros((), dtype=CDTYPE)
    return torch.stack([torch.stack([e, z]), torch.stack([z, e.conj()])])


def apply_1q(states: torch.Tensor, gate: torch.Tensor, q: int, n: int) -> torch.Tensor:
    """states: (B, 2**n). Aplica porta 2x2 no qubit q."""
    B = states.size(0)
    s = states.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
    s = torch.einsum("ab,xiby->xiay", gate, s)
    return s.reshape(B, 2 ** n)


def cnot_perm(c: int, t: int, n: int) -> torch.Tensor:
    idx = torch.arange(2 ** n)
    cbit = (idx >> (n - 1 - c)) & 1
    return idx ^ (cbit << (n - 1 - t))


def ring(n: int) -> list[tuple[int, int]]:
    return [(0, 1)] if n == 2 else [(k, (k + 1) % n) for k in range(n)]


def ansatz_unitary(theta: torch.Tensor, n: int) -> torch.Tensor:
    """U(θ): camadas alternadas de rotações parametrizadas (RY, RZ por qubit) e bloco de
    emaranhamento (anel de CNOTs). theta: (n_layers, n, 2). Retorna matriz (2**n, 2**n)."""
    S = torch.eye(2 ** n, dtype=CDTYPE)            # linhas = estados de base
    for l in range(theta.size(0)):
        for q in range(n):
            S = apply_1q(S, ry(theta[l, q, 0]), q, n)
            S = apply_1q(S, rz(theta[l, q, 1]), q, n)
        for c, t in ring(n):
            S = S[:, cnot_perm(c, t, n)]
    return S.T                                      # S = U^T


def angle_encode(angles: torch.Tensor) -> torch.Tensor:
    """Angle encoding: |ψ(x)> = ⊗_k RY(x_k)|0>. angles: (N, n) -> estados (N, 2**n)."""
    amp = torch.stack([torch.cos(angles / 2), torch.sin(angles / 2)], -1).to(CDTYPE)  # (N,n,2)
    psi = amp[:, 0]
    for k in range(1, angles.size(1)):
        psi = (psi[:, :, None] * amp[:, k, None, :]).reshape(angles.size(0), -1)
    return psi


def amplitude_encode(x: torch.Tensor, n: int) -> torch.Tensor:
    """Amplitude encoding: vetor normalizado nas 2**n amplitudes (trunca / completa com zeros)."""
    D = 2 ** n
    v = torch.zeros(x.size(0), D, dtype=x.dtype)
    m = min(D, x.size(1))
    v[:, :m] = x[:, :m]
    v = v / (v.norm(dim=1, keepdim=True) + 1e-9)
    return v.to(CDTYPE)


def overlap_matrix(psi: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    """Q[i, j] = |<ψ_i| U |ψ_j>|²  (Eq. 6.6) para todos os pares."""
    amp = psi.conj() @ (U @ psi.T)                  # (N, N)
    return amp.real ** 2 + amp.imag ** 2


__all__ = ["ansatz_unitary", "angle_encode", "amplitude_encode", "overlap_matrix", "ring", "math"]
