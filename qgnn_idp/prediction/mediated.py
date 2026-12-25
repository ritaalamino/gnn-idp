"""Evidência de par mediada pelo grafo (iteração 2 do artefato).

Na iteração 1, o decodificador só via o par (i, j) pelos embeddings de nó e por um vetor de
estatísticas calculado fora do grafo. Aqui o decodificador lê o próprio grafo heterogêneo:

  * evidência mediada: para cada nó k não-atividade (contexto, objeto, recurso) ligado a i e a j,
        m_k = MLP_t([h_k ‖ e_ki ‖ e_kj ‖ e_ki ⊙ e_kj]),   c_ij^t = Σ_k m_k
    (um meta-caminho atividade–k–atividade aprendido, por tipo de nó t);
  * evidência direta: atributos das arestas tipadas atividade–atividade entre i e j
    (df, ef, domínio, compartilha_objeto), nos dois sentidos.
"""
from __future__ import annotations

import torch
from torch import nn

from ..data.graph_builder import EDGE_DIM

MEDIATORS = {"context": ("context", "afeta", "activity"),
             "object": ("activity", "manipula", "object"),
             "resource": ("resource", "executa", "activity")}
DIRECT_RELS = ["df", "ef", "dominio", "compartilha_objeto"]
DIRECT_DIM = 2 * len(DIRECT_RELS) * (EDGE_DIM + 1)


def pair_context(sample):
    """Tensores densos (cacheados na amostra) com as arestas atividade–mediador e atividade–atividade."""
    if hasattr(sample, "_pctx"):
        return sample._pctx
    H = sample.hetero
    N = H["activity"].x.size(0)
    med = {}
    for t, (s, rel, d) in MEDIATORS.items():
        if t not in H.node_types or (s, rel, d) not in H.edge_types:
            continue
        K = H[t].x.size(0)
        ei, ea = H[s, rel, d].edge_index, H[s, rel, d].edge_attr
        k, a = (ei[0], ei[1]) if s == t else (ei[1], ei[0])
        E = torch.zeros(K, N, EDGE_DIM)
        M = torch.zeros(K, N)
        E[k, a] = ea
        M[k, a] = 1.0
        med[t] = (E, M)
    D = torch.zeros(N, N, len(DIRECT_RELS) * (EDGE_DIM + 1))
    for r, rel in enumerate(DIRECT_RELS):
        if ("activity", rel, "activity") in H.edge_types:
            ei, ea = H["activity", rel, "activity"].edge_index, H["activity", rel, "activity"].edge_attr
            o = r * (EDGE_DIM + 1)
            D[ei[0], ei[1], o:o + EDGE_DIM] = ea
            D[ei[0], ei[1], o + EDGE_DIM] = 1.0
    sample._pctx = (med, D)
    return sample._pctx


class MediatedPairEvidence(nn.Module):
    def __init__(self, d: int, out: int = 16, dropout: float = 0.2):
        super().__init__()
        self.out = out
        self.mlp = nn.ModuleDict({t: nn.Sequential(nn.Linear(d + 3 * EDGE_DIM, 64), nn.ELU(), nn.Dropout(dropout),
                                                   nn.Linear(64, out), nn.ELU()) for t in MEDIATORS})
        self.direct = nn.Sequential(nn.Linear(DIRECT_DIM, 32), nn.ELU(), nn.Linear(32, out), nn.ELU())
        self.out_dim = out * (len(MEDIATORS) + 1)

    def forward(self, sample, h_all, offsets, cand, heterogeneous=True):
        med, D = pair_context(sample)
        i, j = cand[0], cand[1]
        M = cand.size(1)
        parts = []
        for t in MEDIATORS:
            if t not in med or t not in offsets or not heterogeneous:
                parts.append(torch.zeros(M, self.out))
                continue
            E, mask = med[t]
            K = E.size(0)
            hk = h_all[offsets[t]:offsets[t] + K]
            ei, ej = E[:, i], E[:, j]                              # (K, M, e)
            z = torch.cat([hk[:, None, :].expand(K, M, -1), ei, ej, ei * ej], -1)
            w = (mask[:, i] * mask[:, j])[..., None]
            parts.append((self.mlp[t](z) * w).sum(0))
        if not heterogeneous:                      # ablação homogênea: só df e ef
            D = D.clone()
            D[..., 2 * (EDGE_DIM + 1):] = 0.0
        parts.append(self.direct(torch.cat([D[i, j], D[j, i]], -1)))
        return torch.cat(parts, 1)
