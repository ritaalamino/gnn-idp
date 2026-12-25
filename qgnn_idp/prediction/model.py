"""Camada de predição (Seções 6.6 e 7.5) e montagem do GNN-IDP / QGNN-IDP.

    α_ij = softmax_j( LeakyReLU( aᵀ [W h_i ‖ W h_j] ) )           (Eq. 6.2, sobre pares candidatos)
    p(e_ij = 1)        = σ( MLP([h_i ‖ h_j ‖ A_ij ‖ ε_ij]) + h_iᵀ R h_j )   (Eq. 6.3 + termo bilinear, Seção 7.5)
    p(c_k | e_ij = 1)  = softmax( MLP_k([h_i ‖ h_j ‖ A_ij ‖ ε_ij]) ) com máscara de prontidão (Eq. 6.4)
    L = L_exist + β L_cat                                          (Eq. 6.5)

A_ij = α_ij no GNN-IDP; A_ij = λ α_ij + (1−λ) Q_ij no QGNN-IDP (Eq. 6.7).
ε_ij (opcional) = vetor de evidências do log por par (R, LD, co-ocorrência…), as mesmas que
o catálogo expõe ao analista (RF6). É uma adição desta PoC à Eq. 6.3, ablável por config.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import softmax as seg_softmax, scatter

from ..encoding.gnn_encoder import HeteroGNNEncoder, flatten
from ..quantum.attention import QuantumAttention, ClassicalBilinearAttention
from ..data.graph_builder import PAIR_FEATURES, N_CAT
from .mediated import MediatedPairEvidence


@dataclass
class ModelConfig:
    emb_dim: int = 64
    hidden: int = 128
    heads1: int = 8
    heads2: int = 4
    num_bases: int = 4
    dropout: float = 0.2
    use_rgcn: bool = True
    heterogeneous: bool = True
    pair_heads: int = 4
    use_pair_evidence: bool = True
    # extensão quântica
    quantum: bool = False
    bilinear_ctrl: bool = False  # BIL-IDP: termo bilinear clássico de mesma capacidade no lugar de Q
    n_qubits: int = 4
    q_layers: int = 2
    q_encoding: str = "angle"
    lambda_mix: float = 0.5
    learn_lambda: bool = True
    # treino
    beta: float = 1.0
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 150
    patience: int = 30
    neg_ratio: float = 0.0       # 0 = usa todos os negativos com peso de classe; >0 = amostragem negativa
    # iteração 2: evidência de par lida do próprio grafo heterogêneo
    mediated: bool = False
    med_dim: int = 16
    eps_ple: int = 0             # nº de faixas da codificação linear por partes de ε_ij (0 = ε bruto)
    pos_weight_pow: float = 1.0  # expoente do peso da classe positiva (1 = razão neg/pos)
    decoder_node_emb: bool = True  # False: o decodificador não recebe h_i, h_j nem o termo bilinear

    def dict(self):
        return asdict(self)


class PairAttention(nn.Module):
    """Eq. 6.2 aplicada aos pares candidatos (multi-cabeça), normalizada em [0, 1] pelo máximo da linha."""

    def __init__(self, d: int, heads: int = 4, dh: int = 16):
        super().__init__()
        self.W = nn.Linear(d, heads * dh, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, dh) * 0.1)
        self.h, self.dh = heads, dh

    def forward(self, h: torch.Tensor, cand: torch.Tensor):
        Wh = self.W(h).view(-1, self.h, self.dh)
        e = F.leaky_relu((Wh[cand[0]] * self.a_src).sum(-1) + (Wh[cand[1]] * self.a_dst).sum(-1), 0.2)
        alpha = seg_softmax(e, cand[0], dim=0)                       # softmax sobre j para cada i
        rowmax = scatter(alpha, cand[0], dim=0, reduce="max")
        return alpha, alpha / (rowmax[cand[0]] + 1e-12)


_LIFT, _DELTA = PAIR_FEATURES.index("log_lift"), PAIR_FEATURES.index("delta_influencia")


def ple_encode(x, k):
    """Codificação linear por partes: cada estatística (reescalada para [0, 1]) vira k faixas ordenadas,
    o que dá ao MLP os limiares que árvores de decisão encontram sozinhas."""
    x = x.clone()
    x[:, _LIFT] = (x[:, _LIFT] + 3.0) / 4.0
    x[:, _DELTA] = (x[:, _DELTA] + 1.0) / 2.0
    x = x.clamp(0, 1)
    edges = torch.linspace(0, 1, k + 1)
    return ((x[..., None] - edges[:-1]) * k).clamp(0, 1).flatten(1)


def mlp(i, o, p):
    return nn.Sequential(nn.Linear(i, 128), nn.ELU(), nn.Dropout(p), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, o))


class QGNNIDP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.emb_dim
        self.encoder = HeteroGNNEncoder(out_dim=d, hidden=cfg.hidden, heads1=cfg.heads1, heads2=cfg.heads2,
                                        num_bases=cfg.num_bases, dropout=cfg.dropout, use_rgcn=cfg.use_rgcn)
        self.pair_att = PairAttention(d, cfg.pair_heads)
        self.quantum = QuantumAttention(d, cfg.n_qubits, cfg.q_layers, cfg.q_encoding) if cfg.quantum else None
        if cfg.bilinear_ctrl and not cfg.quantum:
            self.quantum = ClassicalBilinearAttention(d, cfg.n_qubits)
        lam = torch.logit(torch.tensor(min(max(cfg.lambda_mix, 1e-3), 1 - 1e-3)))
        self.lam_raw = nn.Parameter(lam, requires_grad=cfg.learn_lambda and (cfg.quantum or cfg.bilinear_ctrl))
        n_eps = len(PAIR_FEATURES) * max(cfg.eps_ple, 1) if cfg.use_pair_evidence else 0
        n_in = (2 * d if cfg.decoder_node_emb else 0) + cfg.pair_heads + n_eps
        n_med = cfg.med_dim * 4 if cfg.mediated else 0
        self.exist_mlp = mlp(n_in + n_med, 1, cfg.dropout)
        self.cat_mlp = mlp(n_in + n_med, N_CAT, cfg.dropout)
        self.bilinear = nn.Bilinear(d, d, 1)
        self.med = MediatedPairEvidence(d, cfg.med_dim, cfg.dropout) if cfg.mediated else None

    @property
    def lam(self):
        return torch.sigmoid(self.lam_raw) if self.quantum is not None else torch.tensor(1.0)

    def forward(self, sample):
        if not hasattr(sample, "_flat") or sample._flat_het != self.cfg.heterogeneous:
            sample._flat = flatten(sample.hetero, self.cfg.heterogeneous)
            sample._flat_het = self.cfg.heterogeneous
        h_act, h_all, enc_att = self.encoder(sample._flat)
        cand = sample.cand
        alpha_raw, alpha = self.pair_att(h_act, cand)
        Q = None
        A = alpha
        if self.quantum is not None:
            Q = self.quantum(h_act, cand)
            A = self.lam * alpha + (1 - self.lam) * Q[:, None]      # Eq. 6.7
        parts = [h_act[cand[0]], h_act[cand[1]], A] if self.cfg.decoder_node_emb else [A]
        if self.cfg.use_pair_evidence:
            parts.append(ple_encode(sample.pair_x, self.cfg.eps_ple) if self.cfg.eps_ple else sample.pair_x)
        if self.med is not None:
            parts.append(self.med(sample, h_all, sample._flat.offsets, cand, self.cfg.heterogeneous))
        z = torch.cat(parts, 1)
        logit_e = self.exist_mlp(z).squeeze(-1)
        if self.cfg.decoder_node_emb:
            logit_e = logit_e + self.bilinear(h_act[cand[0]], h_act[cand[1]]).squeeze(-1)
        logit_c = self.cat_mlp(z).masked_fill(~sample.cat_mask, -1e4)   # prontidão evidencial
        return dict(logit_exist=logit_e, logit_cat=logit_c, alpha=alpha, alpha_raw=alpha_raw, Q=Q, A=A,
                    enc_att=enc_att)


def idp_loss(out, sample, beta=1.0, pos_weight=None, sel=None, pw_pow=1.0):
    """L = L_exist (BCE com peso de classe) + β L_cat (CE só nos pares positivos)."""
    y, yc, le, lc = sample.y_exist, sample.y_cat, out["logit_exist"], out["logit_cat"]
    if sel is not None:
        y, yc, le, lc = y[sel], yc[sel], le[sel], lc[sel]
    if pos_weight is None:
        pos_weight = ((len(y) - y.sum()) / y.sum().clamp(min=1)) ** pw_pow
    l_exist = F.binary_cross_entropy_with_logits(le, y, pos_weight=torch.as_tensor(pos_weight))
    pos = yc >= 0
    l_cat = F.cross_entropy(lc[pos], yc[pos]) if pos.any() else torch.zeros(())
    return l_exist + beta * l_cat, l_exist.detach(), l_cat.detach()
