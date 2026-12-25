"""Treinamento (Seção 7.5): Adam + decaimento de pesos, agendamento de LR, parada antecipada
pela AUC-PR de validação; limiar de decisão escolhido na validação (máximo F1)."""
from __future__ import annotations

import copy
import random
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .prediction.model import QGNNIDP, ModelConfig, idp_loss


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


@torch.no_grad()
def predict(model, samples):
    model.eval()
    P, PC, outs = [], [], []
    for s in samples:
        o = model(s)
        P.append(torch.sigmoid(o["logit_exist"]).numpy())
        PC.append(torch.softmax(o["logit_cat"], 1).numpy())
        outs.append(o)
    return np.concatenate(P), np.concatenate(PC), outs


def train_model(cfg: ModelConfig, train, val, seed=0, verbose=False):
    set_seed(seed)
    model = QGNNIDP(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
    yv = np.concatenate([s.y_exist.numpy() for s in val])
    best, best_state, wait, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        tot = 0.0
        for k in rng.permutation(len(train)):
            s = train[k]
            sel = None
            if cfg.neg_ratio > 0:                      # amostragem negativa
                pos = torch.where(s.y_exist == 1)[0]
                neg = torch.where(s.y_exist == 0)[0]
                neg = neg[torch.randperm(len(neg))[: int(cfg.neg_ratio * len(pos))]]
                sel = torch.cat([pos, neg])
            out = model(s)
            loss, _, _ = idp_loss(out, s, cfg.beta, sel=sel, pw_pow=cfg.pos_weight_pow)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss)
        pv, _, _ = predict(model, val)
        ap = average_precision_score(yv, pv)
        sched.step(ap)
        hist.append(dict(epoch=ep, loss=tot / len(train), val_auc_pr=ap, lam=float(model.lam)))
        if verbose and ep % 10 == 0:
            print(f"ep {ep:3d} loss {tot / len(train):.4f} val AUC-PR {ap:.4f} λ {float(model.lam):.3f}")
        if ap > best + 1e-4:
            best, best_state, wait = ap, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.train_time_s = time.time() - t0
    model.epochs_run = ep + 1
    return model, hist
