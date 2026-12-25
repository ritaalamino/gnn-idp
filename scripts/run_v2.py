"""Iteração 2: protocolo ampliado (validação com 20 processos, teste novo com 40 processos nunca
consultados na iteração 1), todos os métodos de referência (incl. Inductive Miner) e as variantes
v1/v2 do modelo. Também avalia no teste original (6 processos) e sob ruído crescente.

  python scripts/run_v2.py --out results_v2 --jobs 2
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time, warnings
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

V2 = dict(mediated=True, use_rgcn=False, eps_ple=8, pos_weight_pow=0.5)   # escolhido na validação (dev_validacao_B)
VARIANTS = {   # nome: (overrides, n_sementes, conjunto de treino)
    "GNN-IDP v1": (dict(), 10, "train"),
    "GNN-IDP v2": (V2, 10, "train"),
    "QGNN-IDP v2": (dict(V2, quantum=True, lambda_mix=0.5, learn_lambda=True), 10, "train"),
    "v2 sem evidência mediada": (dict(V2, mediated=False), 5, "train"),
    "v2 sem PLE e reponderação": (dict(mediated=True, use_rgcn=False), 5, "train"),
    "v2 sem estatísticas de par": (dict(V2, use_pair_evidence=False), 5, "train"),
    "v2 homogêneo": (dict(V2, heterogeneous=False), 5, "train"),
    "GNN-IDP v2 (56 processos)": (V2, 5, "train56"),
}
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
SETS = {"train": (100, 28), "train_extra": (300, 28), "val": (400, 20), "test": (500, 40), "test_v1": (134, 6)}


def build(seed, violation=0.05):
    from qgnn_idp.data.synthetic import generate_process, GenConfig
    from qgnn_idp.data.graph_builder import build_graph
    from qgnn_idp.evaluation.inductive_miner import im_scores
    p = generate_process(GenConfig(seed=seed, violation=violation), name=f"S{seed}")
    g = build_graph(p.log, p.model_edges, p.domain_edges, p.labels, name=p.name)
    g.im_score = im_scores(p.log, g.activities, g.cand.numpy()) if violation == 0.05 else None
    g.n_events = len(p.log)
    return g


def make_data(out, jobs):
    path = os.path.join(out, "dados.pkl")
    if os.path.exists(path):
        return path
    tasks = [(k, b + i, 0.05) for k, (b, n) in SETS.items() for i in range(n)]
    tasks += [(f"ruido_{v}", 500 + i, v) for v in LEVELS for i in range(12)]
    with Pool(jobs) as pool:
        gs = pool.starmap(build, [(s, v) for _, s, v in tasks], chunksize=2)
    d = {}
    for (k, _, _), g in zip(tasks, gs):
        d.setdefault(k, []).append(g)
    d["train56"] = d["train"] + d["train_extra"]
    pickle.dump(d, open(path, "wb"))
    return path


def lab(gs):
    return (np.concatenate([s.y_exist.numpy() for s in gs]), np.concatenate([s.y_cat.numpy() for s in gs]))


def evaluate(f, d, pv=None, keep_p=False):
    from qgnn_idp.evaluation.metrics import (best_threshold, detection_metrics, per_category_detection,
                                             classification_metrics)
    from sklearn.metrics import average_precision_score, f1_score
    yv, _ = lab(d["val"])
    pv = f(d["val"])[0] if pv is None else pv
    thr = best_threshold(yv, pv)
    r = dict(threshold=thr)
    for name in ("test", "test_v1"):
        y, yc = lab(d[name])
        p, pc = f(d[name])
        e = dict(deteccao=detection_metrics(y, p, thr), por_categoria=per_category_detection(y, yc, p, thr))
        if pc is not None:
            e["classificacao"] = classification_metrics(yc, pc)
        if keep_p and name == "test":
            e["p"] = np.round(p, 5).tolist()
        r[name] = e
    r["ruido"] = {}
    for v in LEVELS:
        g = d[f"ruido_{v}"]
        y, yc = lab(g)
        p, pc = f(g)
        e = dict(auc_pr=float(average_precision_score(y, p)))
        if pc is not None:
            m = yc >= 0
            e["f1_macro"] = float(f1_score(yc[m], pc[m].argmax(1), average="macro", labels=list(range(5)), zero_division=0))
        r["ruido"][str(v)] = e
    return r


def run_nn(a):
    name, seed, out, path = a
    rp = os.path.join(out, "runs", f"{name.replace(' ', '_')}_{seed}.json")
    if os.path.exists(rp):                       # retomada: execução já concluída
        return json.load(open(rp))
    import torch
    torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    d = pickle.load(open(path, "rb"))
    ov, _, trset = VARIANTS[name]
    cfg = ModelConfig(epochs=150, **ov)
    model, hist = train_model(cfg, d[trset], d["val"], seed=seed)
    t = time.time(); predict(model, d["test"]); inf = (time.time() - t) / len(d["test"])
    r = evaluate(lambda g: predict(model, g)[:2], d, keep_p=seed < 3)
    r.update(variante=name, seed=seed, tempo_treino_s=model.train_time_s, epocas=model.epochs_run,
             inferencia_s_por_log=inf, lambda_final=float(model.lam),
             n_parametros=sum(x.numel() for x in model.parameters()))
    if seed == 0:
        torch.save(dict(cfg=cfg.dict(), state=model.state_dict()), os.path.join(out, f"modelo_{name.replace(' ', '_')}.pt"))
        json.dump(hist, open(os.path.join(out, f"curva_{name.replace(' ', '_')}.json"), "w"))
    print(f"[ok] {name} seed={seed} AUC-PR={r['test']['deteccao']['auc_pr']:.4f} F1={r['test']['deteccao']['f1']:.4f} "
          f"({model.train_time_s:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    json.dump(r, open(rp, "w"))
    return r


def run_baselines(d):
    from qgnn_idp.evaluation.baselines import ShallowBaseline, statistical_scores
    out = []
    for nm, f in (("Estatístico R", lambda g: (statistical_scores(g, "R"), None)),
                  ("Estatístico LD", lambda g: (statistical_scores(g, "LD"), None)),
                  ("Inductive Miner", lambda g: (np.concatenate([s.im_score if s.im_score is not None
                                                                  else np.zeros(s.cand.size(1)) for s in g]), None))):
        r = evaluate(f, d); r.update(variante=nm, seed=0); out.append(r)
    for het, nm, trset, n in ((False, "Raso", "train", 10), (True, "Raso+", "train", 10),
                              (True, "Raso+ (56 processos)", "train56", 5)):
        for sd in range(n):
            b = ShallowBaseline(het=het, seed=sd).fit(d[trset])
            r = evaluate(b.predict, d, keep_p=sd < 3); r.update(variante=nm, seed=sd); out.append(r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v2"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = make_data(a.out, a.jobs)
    d = pickle.load(open(path, "rb"))
    res = run_baselines(d)
    json.dump(res, open(os.path.join(a.out, "baselines.json"), "w"))
    print("baselines ok", flush=True)
    jobs = [(v, s, a.out, path) for v in a.variants for s in range(VARIANTS[v][1])]
    with Pool(a.jobs) as pool:
        res += pool.map(run_nn, jobs, chunksize=1)
    y, yc = lab(d["test"])
    json.dump(dict(y_test=y.tolist(), ycat_test=yc.tolist(), runs=res), open(os.path.join(a.out, "resultados_v2.json"), "w"))
    print("salvo")
