"""Método de referência de mineração clássica (Seção 9.1.2): relações do modelo descoberto pelo
Inductive Miner (Leemans; Fahland; van der Aalst, 2013) tomadas como preditor de dependências.

Para um par candidato (i, j), o escore é 1 quando a árvore de processo descoberta impõe entre
as duas atividades uma relação que o modelo normativo não declara:
  * ancestral comum mais baixo = XOR            -> exclusão mútua;
  * ancestral comum mais baixo = SEQUÊNCIA, i antes de j, e i obrigatória no seu ramo
    (nenhum XOR nem ramo de repetição de laço entre o ancestral e i)      -> precedência existencial de i sobre j.
Caso contrário (paralelo, laço, atividade filtrada), o escore é 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def discover_tree(log: pd.DataFrame, noise_threshold: float = 0.2):
    import pm4py
    df = pd.DataFrame({"case:concept:name": log["case_id"].astype(str), "concept:name": log["activity"].astype(str),
                       "time:timestamp": pd.to_datetime(log["timestamp"])})
    return pm4py.discover_process_tree_inductive(df, noise_threshold=noise_threshold)


def _paths(tree):
    out = {}

    def rec(node, path):
        if node.label is not None:
            out.setdefault(node.label, path)
        for k, ch in enumerate(node.children or []):
            rec(ch, path + [(node, k)])
    rec(tree, [])
    return out


def im_scores(log: pd.DataFrame, activities, cand, noise_threshold: float = 0.2) -> np.ndarray:
    from pm4py.objects.process_tree.obj import Operator
    paths = _paths(discover_tree(log, noise_threshold))
    s = np.zeros(cand.shape[1], dtype=np.float32)
    for m, (i, j) in enumerate(cand.T):
        pi, pj = paths.get(activities[i]), paths.get(activities[j])
        if pi is None or pj is None:
            continue
        d = 0
        while d < min(len(pi), len(pj)) and pi[d][0] is pj[d][0] and pi[d][1] == pj[d][1]:
            d += 1
        if d >= min(len(pi), len(pj)) or pi[d][0] is not pj[d][0]:
            continue
        op = pi[d][0].operator
        if op == Operator.XOR:
            s[m] = 1.0
        elif op == Operator.SEQUENCE and pi[d][1] < pj[d][1]:
            optional = any(n.operator in (Operator.XOR, Operator.OR) or (n.operator == Operator.LOOP and k > 0)
                           for n, k in pi[d + 1:])
            s[m] = 0.0 if optional else 1.0
    return s
