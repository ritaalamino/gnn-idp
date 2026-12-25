"""Seleção de design da iteração 3 sem usar gabarito real: AUC-PR na validação sintética e, como critério
de sanidade sem rótulos, a fração de pares marcados em logs reais sem gabarito (um detector que marca a
maioria dos pares está descalibrado fora da distribuição). O RTFMP não entra nesta escolha."""
import os, sys, pickle, warnings, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
B = dict(mediated=True, use_rgcn=False, eps_ple=8, pos_weight_pow=0.5)
CAND = {"A decodificador com embeddings": B, "B decodificador só com evidência de par": dict(B, decoder_node_emb=False)}

def real_graphs():
    path = "results_v3/grafos_reais_sem_gabarito.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from eval_real_logs import load_logs, dfg_edges
    from qgnn_idp.data.graph_builder import build_graph
    out = {}
    for name, spec in load_logs("data_real").items():
        if name == "RTFMP":
            continue
        out[name] = build_graph(spec["log"], dfg_edges(spec["log"]), [], {}, name=name, cat_mask=spec["mask"])
    pickle.dump(out, open(path, "wb"))
    return out

def job(a):
    name, seed = a
    import torch; torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    from qgnn_idp.evaluation.metrics import best_threshold, detection_metrics, per_category_detection
    d = pickle.load(open("results_v3/dados.pkl", "rb"))
    m, _ = train_model(ModelConfig(epochs=150, **CAND[name]), d["train"], d["val"], seed=seed)
    pv, _, _ = predict(m, d["val"])
    y = np.concatenate([s.y_exist.numpy() for s in d["val"]]); yc = np.concatenate([s.y_cat.numpy() for s in d["val"]])
    thr = best_threshold(y, pv); dm = detection_metrics(y, pv, thr)
    frac = {k: round(float((predict(m, [g])[0] >= thr).mean()), 3) for k, g in real_graphs().items()}
    r = dict(name=name, seed=seed, val={k: round(float(v), 4) for k, v in dm.items()},
             cat={k: round(v["auc_pr"], 3) for k, v in per_category_detection(y, yc, pv, thr).items()},
             fracao_marcada_logs_reais=frac, t=round(m.train_time_s))
    print(r, flush=True); return r

if __name__ == "__main__":
    real_graphs()
    with Pool(2) as p:
        res = p.map(job, [(n, s) for n in CAND for s in (0, 1)], chunksize=1)
    json.dump(res, open("results_v3/dev_validacao_C.json", "w"), indent=1, ensure_ascii=False)
