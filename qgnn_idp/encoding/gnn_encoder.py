"""Camada de codificação GNN (Seções 6.5 e 7.3, Tabela 7.1).

  1  GATConv multi-cabeça   f -> 128 (8 cabeças x 16)   ELU + dropout 0,2
  2  RGCNConv               128 -> 128 (decomposição de base)  ELU + dropout 0,2
  3  GATConv multi-cabeça   128 -> 64 (4 cabeças x 16)  ELU
  4  Linear                 64 -> d

O grafo heterogêneo é achatado em um grafo tipado: cada tipo de nó tem projeção própria
para o espaço comum, e cada aresta carrega (atributos ‖ embedding do tipo de relação).
Assim o peso de atenção do GAT é aprendido "a partir dos embeddings dos dois nós e do tipo
e dos atributos da aresta" (Seção 6.5.2), e o R-GCN dá parametrização própria por relação
(Seção 6.5.3).
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch_geometric.nn import GATConv, RGCNConv

from ..data.graph_builder import EDGE_DIM

NODE_TYPES = ["activity", "resource", "object", "context"]
NODE_DIMS = {"activity": 20, "resource": 2, "object": 3, "context": 3}
BASE_RELS = ["df", "ef", "modelo", "dominio", "executa", "manipula", "compartilha_objeto", "afeta"]
REL_TYPES = BASE_RELS + [f"rev_{r}" for r in BASE_RELS]
HOMOGENEOUS_RELS = {"df", "ef", "modelo", "rev_df", "rev_ef", "rev_modelo"}


@dataclass
class FlatGraph:
    x: dict                 # tipo -> tensor de atributos
    offsets: dict           # tipo -> deslocamento no índice global
    n_nodes: int
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_attr: torch.Tensor


def flatten(hetero, heterogeneous: bool = True) -> FlatGraph:
    types = [t for t in NODE_TYPES if t in hetero.node_types and (heterogeneous or t == "activity")]
    offsets, x, n = {}, {}, 0
    for t in types:
        offsets[t] = n
        x[t] = hetero[t].x
        n += hetero[t].x.size(0)
    eis, ets, eas = [], [], []
    for (s, rel, d) in hetero.edge_types:
        if s not in offsets or d not in offsets:
            continue
        if not heterogeneous and rel not in HOMOGENEOUS_RELS:
            continue
        ei = hetero[s, rel, d].edge_index
        eis.append(torch.stack([ei[0] + offsets[s], ei[1] + offsets[d]]))
        ets.append(torch.full((ei.size(1),), REL_TYPES.index(rel), dtype=torch.long))
        eas.append(hetero[s, rel, d].edge_attr)
    return FlatGraph(x, offsets, n, torch.cat(eis, 1), torch.cat(ets), torch.cat(eas))


class HeteroGNNEncoder(nn.Module):
    def __init__(self, out_dim=64, hidden=128, heads1=8, heads2=4, num_bases=4,
                 dropout=0.2, use_rgcn=True, rel_emb_dim=4, residual=True):
        super().__init__()
        self.proj = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in NODE_DIMS.items()})
        self.rel_emb = nn.Embedding(len(REL_TYPES), rel_emb_dim)
        ed = EDGE_DIM + rel_emb_dim
        self.gat1 = GATConv(hidden, hidden // heads1, heads=heads1, edge_dim=ed, dropout=dropout)
        self.use_rgcn = use_rgcn
        if use_rgcn:
            self.rgcn = RGCNConv(hidden, hidden, num_relations=len(REL_TYPES), num_bases=num_bases)
        self.gat2 = GATConv(hidden, 16, heads=heads2, edge_dim=ed, dropout=dropout)
        self.out = nn.Linear(16 * heads2, out_dim)
        self.act, self.drop, self.residual = nn.ELU(), nn.Dropout(dropout), residual

    def forward(self, g: FlatGraph):
        h = torch.cat([self.proj[t](g.x[t]) for t in g.offsets])
        ea = torch.cat([g.edge_attr, self.rel_emb(g.edge_type)], 1)
        h1 = self.drop(self.act(self.gat1(h, g.edge_index, ea)))
        h = h1 + h if self.residual else h1
        if self.use_rgcn:
            h2 = self.drop(self.act(self.rgcn(h, g.edge_index, g.edge_type)))
            h = h2 + h if self.residual else h2
        h3, (ei, att) = self.gat2(h, g.edge_index, ea, return_attention_weights=True)
        h = self.out(self.act(h3))
        n_act = g.x["activity"].size(0)
        return h[:n_act], h, (ei, att)       # embeddings de atividade, todos, atenção do GAT
