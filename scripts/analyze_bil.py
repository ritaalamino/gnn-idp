"""Compara GNN-IDP, QGNN-IDP e BIL-IDP nas três iterações: médias, diferenças pareadas por semente,
IC de 95% (t), teste t pareado e correção de Holm sobre as nove comparações de AUC-PR global."""
import json, sys, numpy as np
from collections import defaultdict
from scipy import stats
OUT = sys.argv[1] if len(sys.argv) > 1 else "results_bil"
def load():
    R = {}
    by = defaultdict(list)
    for r in json.load(open("results/resultados.json")): by[r["variante"]].append(r)
    R[1] = {"GNN": sorted(by["GNN-IDP"], key=lambda r: r["seed"]), "QGNN": sorted(by["QGNN-IDP"], key=lambda r: r["seed"])}
    for it, (g, q) in {2: ("GNN-IDP v2", "QGNN-IDP v2"), 3: ("GNN-IDP v3", "QGNN-IDP v3")}.items():
        by = defaultdict(list)
        for r in json.load(open(f"results_v{it}/resultados_v{it}.json"))["runs"]: by[r["variante"]].append(r)
        R[it] = {k: [dict(r["test"], seed=r["seed"], lambda_final=r.get("lambda_final"), tempo_treino_s=r.get("tempo_treino_s")) for r in sorted(by[v], key=lambda r: r["seed"])]
                 for k, v in (("GNN", g), ("QGNN", q))}
    bil = json.load(open(f"{OUT}/resultados_bil.json"))
    for it in (1, 2, 3):
        R[it]["BIL"] = sorted([r for r in bil if r["iteracao"] == it], key=lambda r: r["seed"])
        n = len(R[it]["BIL"])
        for k in ("GNN", "QGNN"):
            R[it][k] = R[it][k][:n]
            assert [r["seed"] for r in R[it][k]] == list(range(n)), (it, k)
    return R
def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); a[i] = min(1, run)
    return a
M = {"auc_pr": lambda r: r["deteccao"]["auc_pr"], "f1": lambda r: r["deteccao"]["f1"],
     "C3": lambda r: r["por_categoria"]["2"]["auc_pr"], "C5": lambda r: r["por_categoria"]["4"]["auc_pr"]}
R = load(); out = {"medias": {}, "diferencas": []}
for it in (1, 2, 3):
    for k in ("GNN", "QGNN", "BIL"):
        out["medias"][f"{it}-{k}"] = {m: [float(np.mean([f(r) for r in R[it][k]])), float(np.std([f(r) for r in R[it][k]], ddof=1))] for m, f in M.items()}
        if k != "GNN":
            out["medias"][f"{it}-{k}"]["lambda"] = [float(np.mean([r["lambda_final"] for r in R[it][k]])), float(np.std([r["lambda_final"] for r in R[it][k]], ddof=1))]
        out["medias"][f"{it}-{k}"]["tempo"] = float(np.mean([r["tempo_treino_s"] for r in R[it][k]])); out["medias"][f"{it}-{k}"]["n"] = len(R[it][k])
    for a, b in (("GNN", "QGNN"), ("GNN", "BIL"), ("BIL", "QGNN")):
        for m, f in M.items():
            x = np.array([f(r) for r in R[it][a]]); y = np.array([f(r) for r in R[it][b]]); d = y - x; n = len(d)
            se = d.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.975, n - 1) * se
            p = float(stats.ttest_rel(y, x).pvalue) if d.std() > 0 else 1.0
            out["diferencas"].append(dict(iteracao=it, comparacao=f"{b} − {a}", metrica=m, n=n, delta=float(d.mean()), ic95=[float(d.mean() - h), float(d.mean() + h)], p=p))
fam = [d for d in out["diferencas"] if d["metrica"] == "auc_pr"]
for d, q in zip(fam, holm([d["p"] for d in fam])): d["p_holm"] = float(q)
json.dump(out, open(f"{OUT}/analise_bil.json", "w"), indent=1, ensure_ascii=False)
for k, v in out["medias"].items(): print(k, {a: (round(b[0], 4) if isinstance(b, list) else round(b, 3)) for a, b in v.items()})
for d in out["diferencas"]:
    if d["metrica"] in ("auc_pr", "C3", "C5"):
        print(f"it{d['iteracao']} {d['comparacao']:12s} {d['metrica']:6s} Δ={d['delta']:+.4f} IC95=[{d['ic95'][0]:+.4f}, {d['ic95'][1]:+.4f}] p={d['p']:.3f}" + (f" holm={d['p_holm']:.3f}" if "p_holm" in d else ""))
