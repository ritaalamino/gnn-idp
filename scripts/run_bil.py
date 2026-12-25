"""Controle clássico da extensão quântica (BIL-IDP) nas três iterações, com as mesmas sementes do
QGNN-IDP (5, 10 e 5). Salva uma execução por arquivo (retomável).

  python scripts/run_bil.py --out results_bil --jobs 2
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, warnings
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
BIL = dict(bilinear_ctrl=True, lambda_mix=0.5, learn_lambda=True)
V2 = dict(mediated=True, use_rgcn=False, eps_ple=8, pos_weight_pow=0.5)
IT = {1: (dict(BIL), 5), 2: (dict(V2, **BIL), 10), 3: (dict(V2, decoder_node_emb=False, **BIL), 5)}


def job(a):
    it, seed, out = a
    rp = os.path.join(out, f"it{it}_seed{seed}.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    import torch
    torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    cfg = ModelConfig(epochs=150, **IT[it][0])
    if it == 1:
        import run_experiments as R1
        gs = pickle.load(open("results/grafos.pkl", "rb"))
        tr, va, te = gs[:28], gs[28:34], gs[34:]
        model, _ = train_model(cfg, tr, va, seed=seed)
        pv = predict(model, va)[0]; p, pc, _ = predict(model, te)
        e = R1.evaluate(p, pc, pv, va, te)
        r = dict(deteccao=e["deteccao"], por_categoria=e["por_categoria"], classificacao=e["classificacao"])
    else:
        import run_v2 as R2
        d = pickle.load(open(f"results_v{it}/dados.pkl", "rb"))
        model, _ = train_model(cfg, d["train"], d["val"], seed=seed)
        e = R2.evaluate(lambda g: predict(model, g)[:2], d)["test"]
        r = dict(deteccao=e["deteccao"], por_categoria=e["por_categoria"], classificacao=e["classificacao"])
    r.update(iteracao=it, seed=seed, tempo_treino_s=model.train_time_s, lambda_final=float(model.lam),
             n_parametros=sum(x.numel() for x in model.parameters()))
    json.dump(r, open(rp, "w"))
    print(f"[ok] it{it} seed={seed} AUC-PR={r['deteccao']['auc_pr']:.4f} lam={r['lambda_final']:.3f} ({model.train_time_s:.0f}s)", flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_bil"); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(it, s, a.out) for it in (1, 2, 3) for s in range(IT[it][1])]
    with Pool(a.jobs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    json.dump(res, open(os.path.join(a.out, "resultados_bil.json"), "w"))
    print("salvo")
