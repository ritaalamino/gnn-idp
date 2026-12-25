"""Métricas de eficácia (Seção 4.6.2)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_fscore_support,
                             f1_score, confusion_matrix)

from ..data.graph_builder import N_CAT


def best_threshold(y, p):
    ts = np.unique(np.round(p, 4))
    best, bt = -1, 0.5
    for t in ts[:: max(1, len(ts) // 400)]:
        f = f1_score(y, p >= t, zero_division=0)
        if f > best:
            best, bt = f, t
    return float(bt)


def detection_metrics(y, p, thr):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p >= thr, average="binary", zero_division=0)
    return dict(precisao=pr, revocacao=rc, f1=f1, auc_roc=roc_auc_score(y, p), auc_pr=average_precision_score(y, p))


def per_category_detection(y, ycat, p, thr):
    """AUC-PR e revocação por categoria: positivos da categoria c contra todos os negativos."""
    out = {}
    for c in range(N_CAT):
        m = (ycat == c) | (y == 0)
        if (ycat == c).sum() == 0:
            continue
        out[c] = dict(auc_pr=average_precision_score(ycat[m] == c, p[m]),
                      revocacao=float((p[ycat == c] >= thr).mean()))
    return out


def classification_metrics(ycat, pcat):
    """Sobre os pares positivos verdadeiros: F1 macro/micro, F1 por categoria, matriz de confusão."""
    m = ycat >= 0
    yt, yp = ycat[m], pcat[m].argmax(1)
    labels = list(range(N_CAT))
    return dict(f1_macro=f1_score(yt, yp, average="macro", labels=labels, zero_division=0),
                f1_micro=f1_score(yt, yp, average="micro", labels=labels, zero_division=0),
                f1_por_categoria=f1_score(yt, yp, average=None, labels=labels, zero_division=0).tolist(),
                confusao=confusion_matrix(yt, yp, labels=labels).tolist())
