"""Artefato de externalização (RF6, Seção 7.5): catálogo de dependências detectadas com
evidências por par — probabilidade, categoria DI-PO, estatísticas do log, casos de suporte,
pesos de atenção (par e codificador) e, no QGNN-IDP, a correlação quântica Q_ij."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data.graph_builder import PAIR_FEATURES
from ..data.synthetic import CATEGORIES, CAT_CODES
from ..encoding.gnn_encoder import REL_TYPES


def _node_label(sample, gidx):
    fg = sample._flat
    for t, off in sorted(fg.offsets.items(), key=lambda kv: -kv[1]):
        if gidx >= off:
            names = sample.node_names.get(t, [])
            k = gidx - off
            return f"{t}:{names[k] if k < len(names) else k}"
    return str(gidx)


def build_catalog(sample, out, threshold=0.5, top_neighbors=3, only_positive=True):
    p = torch.sigmoid(out["logit_exist"]).detach().numpy()
    pc = torch.softmax(out["logit_cat"], 1).detach().numpy()
    cand = sample.cand.numpy()
    acts = sample.activities
    ei, att = out["enc_att"]
    ei, att = ei.numpy(), att.detach().mean(1).numpy()
    # rótulo de relação de cada aresta do codificador
    fg = sample._flat
    rel_of = {}
    for k in range(fg.edge_index.size(1)):
        rel_of[(int(fg.edge_index[0, k]), int(fg.edge_index[1, k]))] = REL_TYPES[int(fg.edge_type[k])]
    rows = []
    idx = np.where(p >= threshold)[0] if only_positive else np.arange(len(p))
    for m in idx[np.argsort(-p[idx])]:
        i, j = cand[:, m]
        k = int(pc[m].argmax())
        inc = np.where((ei[1] == j) & (ei[0] != j))[0]
        top = inc[np.argsort(-att[inc])][:top_neighbors]
        viz = "; ".join(f"{_node_label(sample, ei[0, e])} [{rel_of.get((ei[0, e], ei[1, e]), '?')}] "
                        f"α={att[e]:.2f}" for e in top)
        ev = {f: float(sample.pair_x[m, PAIR_FEATURES.index(f)]) for f in
              ("R_j_req_i", "LD_ij", "P_j_dado_i", "exclusividade", "delta_influencia", "aresta_ontologia")}
        gt = int(sample.y_cat[m])
        rows.append(dict(
            fonte=acts[i], alvo=acts[j], p_existencia=round(float(p[m]), 4),
            categoria=f"{CAT_CODES[k]} {CATEGORIES[k]}", p_categoria=round(float(pc[m, k]), 4),
            **{k2: round(v, 3) for k2, v in ev.items()},
            casos_suporte=int(sample.support[m]),
            atencao_par=round(float(out["A"][m].mean()), 4),
            Q_quantica=None if out["Q"] is None else round(float(out["Q"][m]), 4),
            vizinhos_atencao_alvo=viz,
            gabarito=(f"{CAT_CODES[gt]} {CATEGORIES[gt]}" if gt >= 0 else "—")))
    return pd.DataFrame(rows)
