"""Métodos de referência (Seção 9.1.2).

  * Estatístico R (Andree et al., 2025): escore = R(j ← i), implicação existencial.
  * Estatístico LD (Kourani et al., 2023): escore = LD(i, j).
  * Raso: classificador sobre atributos de par do log (sem aprendizado de representação).
  * Raso+: idem, acrescido das evidências heterogêneas achatadas (objetos, contexto,
    atributos de nó) — controle mais exigente, que isola o ganho do aprendizado em grafo.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..data.graph_builder import PAIR_FEATURES, N_CAT

IR, ILD = PAIR_FEATURES.index("R_j_req_i"), PAIR_FEATURES.index("LD_ij")


def stack(samples, het=False):
    X = np.concatenate([np.hstack([s.pair_x.numpy(), s.het_pair_x.numpy()]) if het else s.pair_x.numpy()
                        for s in samples])
    y = np.concatenate([s.y_exist.numpy() for s in samples]).astype(int)
    yc = np.concatenate([s.y_cat.numpy() for s in samples])
    return X, y, yc


def statistical_scores(samples, which="R"):
    k = IR if which == "R" else ILD
    return np.concatenate([s.pair_x[:, k].numpy() for s in samples])


class ShallowBaseline:
    def __init__(self, het=False, seed=0):
        self.het = het
        self.det = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                  random_state=seed)
        self.cat = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced",
                                                  random_state=seed)

    def fit(self, samples):
        X, y, yc = stack(samples, self.het)
        self.det.fit(X, y)
        self.cat.fit(X[yc >= 0], yc[yc >= 0])
        return self

    def predict(self, samples):
        X, _, _ = stack(samples, self.het)
        p = self.det.predict_proba(X)[:, 1]
        pc = np.zeros((len(X), N_CAT))
        pc[:, self.cat.classes_] = self.cat.predict_proba(X)
        return p, pc
