"""Seleção de design da iteração 2 usando apenas a partição de validação (o teste não é consultado)."""
import os, sys, pickle, warnings, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
CAND = {
    "v1": dict(),
    "v2 mediada": dict(mediated=True),
    "v2 mediada sem R-GCN": dict(mediated=True, use_rgcn=False),
    "v2 mediada sem eps": dict(mediated=True, use_pair_evidence=False),
    "v2 mediada sem R-GCN lr1e-3": dict(mediated=True, use_rgcn=False, lr=1e-3),
}

def job(a):
    name, seed = a
    import torch; torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    from qgnn_idp.evaluation.metrics import best_threshold, per_category_detection
    from sklearn.metrics import average_precision_score, f1_score
    gs = pickle.load(open("results/grafos.pkl", "rb"))
    tr, va = gs[:28], gs[28:34]
    m, hist = train_model(ModelConfig(epochs=150, **CAND[name]), tr, va, seed=seed)
    pv, _, _ = predict(m, va)
    y = np.concatenate([s.y_exist.numpy() for s in va]); yc = np.concatenate([s.y_cat.numpy() for s in va])
    thr = best_threshold(y, pv)
    pc = per_category_detection(y, yc, pv, thr)
    r = dict(name=name, seed=seed, val_ap=float(average_precision_score(y, pv)), val_f1=float(f1_score(y, pv >= thr)),
             cat={k: round(v["auc_pr"], 3) for k, v in pc.items()}, t=m.train_time_s, ep=m.epochs_run)
    print(r, flush=True)
    return r

if __name__ == "__main__":
    names = sys.argv[1:] or list(CAND)
    with Pool(2) as p:
        res = p.map(job, [(n, s) for n in names for s in (0, 1)], chunksize=1)
    json.dump(res, open("results/dev_validacao.json", "w"), indent=1)
