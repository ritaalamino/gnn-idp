"""Experimentos do Capítulo 9 em dados sintéticos com gabarito exato.

  H1: GNN-IDP vs métodos de referência (estatístico R, estatístico LD, Raso, Raso+)
  Ablação 9.4.1: sem evidência de par; grafo homogêneo (só atividades); sem R-GCN
  H2 (9.4.2): QGNN-IDP (λ aprendido) vs GNN-IDP (λ = 1), por categoria DI-PO

Uso:  python scripts/run_experiments.py --seeds 5 --epochs 150 --jobs 2
"""
from __future__ import annotations

import argparse, json, os, pickle, sys, time, warnings
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

VARIANTS = {
    "GNN-IDP": dict(),
    "QGNN-IDP": dict(quantum=True, lambda_mix=0.5, learn_lambda=True),
    "GNN-IDP sem evidência de par": dict(use_pair_evidence=False),
    "GNN-IDP homogêneo": dict(heterogeneous=False),
    "GNN-IDP sem R-GCN": dict(use_rgcn=False),
}


def load_data(n_proc, seed, cache):
    from qgnn_idp.data.synthetic import generate_corpus
    from qgnn_idp.data.graph_builder import build_graph
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    procs = generate_corpus(n_proc, base_seed=seed)
    gs = [build_graph(p.log, p.model_edges, p.domain_edges, p.labels, name=p.name) for p in procs]
    pickle.dump(gs, open(cache, "wb"))
    return gs


def evaluate(p, pc, pv, val, test):
    from qgnn_idp.evaluation.metrics import (best_threshold, detection_metrics, per_category_detection,
                                             classification_metrics)
    yv = np.concatenate([s.y_exist.numpy() for s in val])
    y = np.concatenate([s.y_exist.numpy() for s in test])
    yc = np.concatenate([s.y_cat.numpy() for s in test])
    thr = best_threshold(yv, pv)
    r = dict(threshold=thr, deteccao=detection_metrics(y, p, thr),
             por_categoria=per_category_detection(y, yc, p, thr))
    if pc is not None:
        r["classificacao"] = classification_metrics(yc, pc)
    return r


def run_variant(args):
    name, overrides, seed, epochs, cache, split, outdir = args
    import torch
    torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    gs = pickle.load(open(cache, "rb"))
    tr, va, te = gs[:split[0]], gs[split[0]:split[1]], gs[split[1]:]
    cfg = ModelConfig(epochs=epochs, **overrides)
    model, hist = train_model(cfg, tr, va, seed=seed)
    pv, _, _ = predict(model, va)
    t = time.time()
    p, pc, _ = predict(model, te)
    inf = (time.time() - t) / len(te)
    r = evaluate(p, pc, pv, va, te)
    r.update(variante=name, seed=seed, tempo_treino_s=model.train_time_s, epocas=model.epochs_run,
             inferencia_s_por_log=inf, lambda_final=float(model.lam),
             n_parametros=sum(x.numel() for x in model.parameters()))
    if seed == 0 and name in ("GNN-IDP", "QGNN-IDP"):
        torch.save(dict(cfg=cfg.dict(), state=model.state_dict()),
                   os.path.join(outdir, f"modelo_{name}.pt"))
        json.dump(hist, open(os.path.join(outdir, f"curva_{name}.json"), "w"))
    print(f"[ok] {name} seed={seed} AUC-PR={r['deteccao']['auc_pr']:.4f} "
          f"F1macro={r['classificacao']['f1_macro']:.4f} ({model.train_time_s:.0f}s)", flush=True)
    return r


def run_baselines(gs, split, seeds):
    from qgnn_idp.evaluation.baselines import ShallowBaseline, statistical_scores
    tr, va, te = gs[:split[0]], gs[split[0]:split[1]], gs[split[1]:]
    out = []
    for which in ("R", "LD"):
        r = evaluate(statistical_scores(te, which), None, statistical_scores(va, which), va, te)
        r.update(variante=f"Estatístico {which}", seed=0)
        out.append(r)
    for het, nm in ((False, "Raso"), (True, "Raso+")):
        for sd in range(seeds):
            b = ShallowBaseline(het=het, seed=sd).fit(tr)
            pv, _ = b.predict(va)
            p, pc = b.predict(te)
            r = evaluate(p, pc, pv, va, te)
            r.update(variante=nm, seed=sd)
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--n-proc", type=int, default=40)
    ap.add_argument("--data-seed", type=int, default=100)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "grafos.pkl")
    gs = load_data(a.n_proc, a.data_seed, cache)
    n = len(gs)
    split = (int(0.7 * n), int(0.85 * n))     # partição por processo: nenhum par vaza entre partições
    res = run_baselines(gs, split, a.seeds)
    jobs = [(v, VARIANTS[v], s, a.epochs, cache, split, a.out) for v in a.variants for s in range(a.seeds)]
    with Pool(a.jobs) as pool:
        res += pool.map(run_variant, jobs, chunksize=1)
    json.dump(res, open(os.path.join(a.out, "resultados.json"), "w"), indent=1)
    print("salvo em", os.path.join(a.out, "resultados.json"))


if __name__ == "__main__":
    main()
