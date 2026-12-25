"""Iteração 3: benchmark mais rico (tamanho variável, laços, ruído misto por processo) e treino nele.
Avalia também no teste da iteração 2 (ruído fixo de 5%) e nos conjuntos de robustez (0% a 30%).
Salva os modelos de todas as sementes (ensemble usado nos logs reais).

  python scripts/run_v3.py --out results_v3 --jobs 2      # requer results_v2/dados.pkl
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time, warnings
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from run_v2 import evaluate, lab, LEVELS

V2 = dict(mediated=True, use_rgcn=False, eps_ple=8, pos_weight_pow=0.5)
V3 = dict(V2, decoder_node_emb=False)     # escolhido em dev_validation3.py (sem gabarito real)
VARIANTS = {   # nome: (overrides, sementes, treino, validação)
    "GNN-IDP v3": (V3, 10, "train", "val"),
    "v3 decodificador com embeddings": (V2, 5, "train", "val"),
    "QGNN-IDP v3": (dict(V3, quantum=True, lambda_mix=0.5, learn_lambda=True), 5, "train", "val"),
    "GNN-IDP v2 (treino antigo)": (V2, 5, "train_old", "val_old"),
}
SETS = {"train": (20000, 56), "val": (21000, 20), "test": (22000, 40)}


def build(seed):
    from qgnn_idp.data.synthetic import generate_corpus_v3
    from qgnn_idp.data.graph_builder import build_graph
    from qgnn_idp.evaluation.inductive_miner import im_scores
    p = generate_corpus_v3(1, base_seed=seed)[0]
    g = build_graph(p.log, p.model_edges, p.domain_edges, p.labels, name=p.name, cat_mask=p.cat_mask)
    g.im_score = im_scores(p.log, g.activities, g.cand.numpy())
    g.n_events, g.gen = len(p.log), dict(n_blocks=p.cfg.n_blocks, n_cases=p.cfg.n_cases, violation=p.cfg.violation,
                                         event_noise=p.cfg.event_noise, structures=list(p.cfg.structures),
                                         n_resources=p.cfg.n_resources, cat_mask=p.cat_mask)
    return g


def make_data(out, jobs):
    path = os.path.join(out, "dados.pkl")
    if os.path.exists(path):
        return path
    tasks = [(k, b + i) for k, (b, n) in SETS.items() for i in range(n)]
    with Pool(jobs) as pool:
        gs = pool.map(build, [s for _, s in tasks], chunksize=2)
    d = {}
    for (k, _), g in zip(tasks, gs):
        d.setdefault(k, []).append(g)
    old = pickle.load(open("results_v2/dados.pkl", "rb"))
    d.update(train_old=old["train"], val_old=old["val"], test_v1=old["test"])     # test_v1 = teste da iteração 2
    for v in LEVELS:
        d[f"ruido_{v}"] = old[f"ruido_{v}"]
    pickle.dump(d, open(path, "wb"))
    return path


def view(d, val):
    e = dict(d); e["val"] = d[val]; return e


def run_nn(a):
    name, seed, out, path = a
    tag = name.replace(" ", "_").replace("(", "").replace(")", "")
    rp = os.path.join(out, "runs", f"{tag}_{seed}.json")
    if os.path.exists(rp):
        return json.load(open(rp))
    import torch
    torch.set_num_threads(1)
    from qgnn_idp.prediction.model import ModelConfig
    from qgnn_idp.train import train_model, predict
    d = pickle.load(open(path, "rb"))
    ov, _, trset, valset = VARIANTS[name]
    cfg = ModelConfig(epochs=150, **ov)
    model, hist = train_model(cfg, d[trset], d[valset], seed=seed)
    t = time.time(); predict(model, d["test"]); inf = (time.time() - t) / len(d["test"])
    r = evaluate(lambda g: predict(model, g)[:2], view(d, valset), keep_p=True)
    r.update(variante=name, seed=seed, tempo_treino_s=model.train_time_s, epocas=model.epochs_run,
             inferencia_s_por_log=inf, lambda_final=float(model.lam),
             n_parametros=sum(x.numel() for x in model.parameters()))
    os.makedirs(os.path.join(out, "modelos"), exist_ok=True)
    torch.save(dict(cfg=cfg.dict(), state=model.state_dict(), threshold=r["threshold"]),
               os.path.join(out, "modelos", f"{tag}_{seed}.pt"))
    if seed == 0:
        json.dump(hist, open(os.path.join(out, f"curva_{tag}.json"), "w"))
    print(f"[ok] {name} seed={seed} AUC-PR={r['test']['deteccao']['auc_pr']:.4f} F1={r['test']['deteccao']['f1']:.4f} "
          f"v2test={r['test_v1']['deteccao']['auc_pr']:.4f} ({model.train_time_s:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    json.dump(r, open(rp, "w"))
    return r


def run_baselines(d, out):
    from qgnn_idp.evaluation.baselines import ShallowBaseline, statistical_scores
    res = []
    for nm, f in (("Estatístico R", lambda g: (statistical_scores(g, "R"), None)),
                  ("Estatístico LD", lambda g: (statistical_scores(g, "LD"), None)),
                  ("Inductive Miner", lambda g: (np.concatenate([s.im_score if getattr(s, "im_score", None) is not None
                                                                  else np.zeros(s.cand.size(1)) for s in g]), None))):
        r = evaluate(f, d); r.update(variante=nm, seed=0); res.append(r)
    os.makedirs(os.path.join(out, "modelos"), exist_ok=True)
    for het, nm, trset, valset, n in ((False, "Raso", "train", "val", 10), (True, "Raso+", "train", "val", 10),
                                      (True, "Raso+ (treino antigo)", "train_old", "val_old", 5)):
        for sd in range(n):
            b = ShallowBaseline(het=het, seed=sd).fit(d[trset])
            r = evaluate(b.predict, view(d, valset), keep_p=True); r.update(variante=nm, seed=sd); res.append(r)
            if trset == "train":
                pickle.dump(dict(model=b, threshold=r["threshold"]),
                            open(os.path.join(out, "modelos", f"{nm.replace('+', 'mais')}_{sd}.pkl"), "wb"))
    return res


def ensemble(d, out, name="GNN-IDP v3", n=10):
    import torch
    from qgnn_idp.prediction.model import QGNNIDP, ModelConfig
    from qgnn_idp.train import predict
    tag = name.replace(" ", "_")
    ms = []
    for s in range(n):
        ck = torch.load(os.path.join(out, "modelos", f"{tag}_{s}.pt"), weights_only=False)
        m = QGNNIDP(ModelConfig(**ck["cfg"])); m.load_state_dict(ck["state"]); ms.append(m)
    def f(g):
        P = [predict(m, g)[:2] for m in ms]
        return np.mean([p for p, _ in P], 0), np.mean([pc for _, pc in P], 0)
    r = evaluate(f, d, keep_p=True); r.update(variante=f"{name} (ensemble)", seed=0)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v3"); ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = make_data(a.out, a.jobs)
    d = pickle.load(open(path, "rb"))
    res = run_baselines(d, a.out)
    print("baselines ok", flush=True)
    jobs = [(v, s, a.out, path) for v in VARIANTS for s in range(VARIANTS[v][1])]
    with Pool(a.jobs) as pool:
        res += pool.map(run_nn, jobs, chunksize=1)
    res.append(ensemble(d, a.out))
    y, yc = lab(d["test"])
    json.dump(dict(y_test=y.tolist(), ycat_test=yc.tolist(), runs=res), open(os.path.join(a.out, "resultados_v3.json"), "w"))
    print("salvo")
