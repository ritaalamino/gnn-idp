"""Valida o simulador PyTorch contra o PennyLane (valores e gradientes por parameter shift)."""
import torch
from qgnn_idp.quantum.simulator import ansatz_unitary, angle_encode, overlap_matrix
from qgnn_idp.quantum.pennylane_backend import make_qnode


def test_simulator_matches_pennylane_values_and_parameter_shift_grads():
    torch.manual_seed(0)
    for n, L in [(2, 1), (3, 2), (4, 2)]:
        ang = torch.rand(3, n) * 3.0
        theta = torch.randn(L, n, 2, requires_grad=True)
        Q = overlap_matrix(angle_encode(ang), ansatz_unitary(theta, n))
        qn = make_qnode(n, L)
        theta_pl = theta.detach().clone().requires_grad_(True)
        for i, j in [(0, 1), (2, 0), (1, 1)]:
            q_pl = qn(ang[i], ang[j], theta_pl)
            assert abs(float(Q[i, j]) - float(q_pl)) < 1e-5
            g_sim, = torch.autograd.grad(Q[i, j], theta, retain_graph=True)
            g_pl, = torch.autograd.grad(q_pl, theta_pl)
            assert torch.allclose(g_sim, g_pl.float(), atol=1e-4)


def test_unitarity_and_range():
    theta = torch.randn(2, 4, 2)
    U = ansatz_unitary(theta, 4)
    assert torch.allclose(U.conj().T @ U, torch.eye(16, dtype=U.dtype), atol=1e-5)
    Q = overlap_matrix(angle_encode(torch.rand(5, 4)), U)
    assert (Q >= -1e-6).all() and (Q <= 1 + 1e-6).all()
