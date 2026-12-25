"""Robustez ao ruído (Seção 9.5): modelos treinados com violação = 5% são avaliados em logs de
teste regenerados com taxas de violação crescentes. Também salva as predições de teste para
curvas precisão-revocação.

  python scripts/run_robustness.py --seeds 5 --out results
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, warnings
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
VARS = {"GNN-IDP": dict(), "QGNN-IDP": dict(quantum=True, lambda_mix=0.5, learn_lambda=True)}


def test_sets(out, n_proc=40, data_seed=100):
    from qgnn_idp.data.synthetic import generate_process, GenConfig
    from qgnn_idp.data.graph_builder import build_graph
    path = os.path.join(out, "grafos_ruido.pkl")
    if os.path.exists(path):
        return path
    d = {}
    for v in LEVELS:
        d[v] = []
        for k in range(int(0.85 * n_proc), n_proc):
            p = generate_process(GenConfig(seed=data_seed + k, violation=v), name=f"P{k:02d}")
            d[v].append(build_graph(p.log, p.model_edges, p.domain_edges, p.labels, name=p.name))
    pickle.dump(d, open(path, "wb"))
    return path


def score(y, yc, p, pc):
    from sklearn.metrics import average_precision_score, f1_score
    m = yc >= 0
    return dict(auc_pr=float(average_precision_score(y, p)),
                f1_macro=float(f1_score(yc[m], pc[m].argmax(1), average="macro", labels=list(range(5)), zero_division=0)))


def lab(gs):
    return (np.concatenate([s.y_exist.numpy() for s in gs]), np.concatenate([s.y_cat.numpy() for s in gs]))


def job(a):
    name, seed, out, noise_path = a
    import torch
    torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    from qgnn_idp.evaluation.baselines import ShallowBaseline
    gs = pickle.load(open(os.path.join(out, "grafos.pkl"), "rb"))
    noise = pickle.load(open(noise_path, "rb"))
    tr, va, te = gs[:28], gs[28:34], gs[34:]
    if name in VARS:
        model, _ = train_model(ModelConfig(epochs=150, **VARS[name]), tr, va, seed=seed)
        f = lambda g: predict(model, g)[:2]
    else:
        b = ShallowBaseline(het=(name == "Raso+"), seed=seed).fit(tr)
        f = b.predict
    p, pc = f(te)
    y, yc = lab(te)
    r = dict(variante=name, seed=seed, base=score(y, yc, p, pc), p_test=p.tolist(), ruido={})
    for v, g in noise.items():
        pp, ppc = f(g)
        yy, yyc = lab(g)
        r["ruido"][str(v)] = score(yy, yyc, pp, ppc)
    print("[ok]", name, seed, r["base"], flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    npth = test_sets(a.out)
    jobs = [(n, s, a.out, npth) for n in ["Raso", "Raso+", "GNN-IDP", "QGNN-IDP"] for s in range(a.seeds)]
    with Pool(a.jobs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    gs = pickle.load(open(os.path.join(a.out, "grafos.pkl"), "rb"))
    y, yc = lab(gs[34:])
    json.dump(dict(y_test=y.tolist(), ycat_test=yc.tolist(), runs=res),
              open(os.path.join(a.out, "robustez.json"), "w"))
