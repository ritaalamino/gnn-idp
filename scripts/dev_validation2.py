"""Seleção de design da iteração 2 (rodada B), só com a validação ampliada (20 processos)."""
import os, sys, pickle, warnings, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
B = dict(mediated=True, use_rgcn=False)
CAND = {"A v2": B, "B v2+PLE8": dict(B, eps_ple=8), "C v2+pw0.5": dict(B, pos_weight_pow=0.5),
        "D v2+PLE8+pw0.5": dict(B, eps_ple=8, pos_weight_pow=0.5)}

def job(a):
    name, seed = a
    import torch; torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    from qgnn_idp.evaluation.metrics import best_threshold, per_category_detection, detection_metrics
    d = pickle.load(open("results_v2/dados.pkl", "rb"))
    m, _ = train_model(ModelConfig(epochs=150, **CAND[name]), d["train"], d["val"], seed=seed)
    pv, _, _ = predict(m, d["val"])
    y = np.concatenate([s.y_exist.numpy() for s in d["val"]]); yc = np.concatenate([s.y_cat.numpy() for s in d["val"]])
    thr = best_threshold(y, pv); dm = detection_metrics(y, pv, thr)
    r = dict(name=name, seed=seed, val={k: round(float(v), 4) for k, v in dm.items()},
             cat={k: round(v["auc_pr"], 3) for k, v in per_category_detection(y, yc, pv, thr).items()}, t=round(m.train_time_s), ep=m.epochs_run)
    print(r, flush=True); return r

if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(job, [(n, s) for n in CAND for s in (0, 1)], chunksize=1)
    json.dump(res, open("results_v2/dev_validacao_B.json", "w"), indent=1)
