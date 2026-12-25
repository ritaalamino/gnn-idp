"""Aplicação a logs reais (transferência sem retreino: modelos treinados só em dados sintéticos).

  RTFMP      gabarito parcial de Felice, Bastos e Sell (data_real/rtfmp_gold.json)
  BPIC 2012, BPIC 2017 (ofertas), Helpdesk, Receipt (WABO)   sem gabarito: aplicação qualitativa

Os logs vêm do 4TU.ResearchData (cópias públicas nos dados de teste do PM4Py). Coloque em data_real/:
roadtraffic.parquet, bpic2012.parquet, 05_bpic2017.parquet, helpdesk.parquet, receipt.parquet.

  python scripts/eval_real_logs.py --models results_v3/modelos --out results_real
"""
from __future__ import annotations
import argparse, glob, json, os, pickle, sys, time, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from sklearn.metrics import average_precision_score, roc_auc_score
from qgnn_idp.data.log_io import normalize
from qgnn_idp.data.graph_builder import build_graph, PAIR_FEATURES
from qgnn_idp.data.synthetic import CATEGORIES, CAT_CODES
from qgnn_idp.prediction.model import QGNNIDP, ModelConfig
from qgnn_idp.evaluation.inductive_miner import im_scores

IR, ILD, IEX = (PAIR_FEATURES.index(k) for k in ("R_j_req_i", "LD_ij", "exclusividade"))
XES = dict(case_col="case:concept:name", act_col="concept:name", ts_col="time:timestamp", resource_col="org:resource")


def dfg_edges(log, min_frac=0.01):
    """Sem modelo normativo: o grafo directly-follows (≥1% dos casos) faz o papel de modelo explícito."""
    l = log.sort_values(["case_id", "timestamp"], kind="stable")
    nxt = l.groupby("case_id")["activity"].shift(-1)
    df = pd.DataFrame({"a": l["activity"], "b": nxt, "c": l["case_id"]}).dropna().drop_duplicates()
    n = df.groupby(["a", "b"]).size() / log["case_id"].nunique()
    return [k for k, v in n.items() if v >= min_frac and k[0] != k[1]]


def load_logs(d):
    out = {}
    rt = pd.read_parquet(f"{d}/roadtraffic.parquet")
    out["RTFMP"] = dict(log=normalize(rt, objects_col=None, context_cols=[], **XES), mask=[1, 1, 0, 0, 1])
    b12 = pd.read_parquet(f"{d}/bpic2012.parquet")
    b12 = b12[b12["lifecycle:transition"] == "COMPLETE"]
    out["BPIC 2012"] = dict(log=normalize(b12, objects_col=None, context_cols=[], **XES), mask=[1, 1, 0, 0, 1])
    b17 = pd.read_parquet(f"{d}/05_bpic2017.parquet").copy()
    b17["objects"] = "OFFER-" + b17["case:concept:name"].astype(str)        # cada oferta é um objeto
    b17["app"] = b17["case:ApplicationID"].astype(str)                       # caso = pedido de crédito (1:n ofertas)
    out["BPIC 2017 (offers)"] = dict(log=normalize(b17, case_col="app", act_col="concept:name", ts_col="time:timestamp",
                                                   resource_col="org:resource", objects_col="objects", context_cols=[]),
                                     mask=[1, 1, 0, 1, 1])
    hd = pd.read_parquet(f"{d}/helpdesk.parquet")
    out["Helpdesk"] = dict(log=normalize(hd, objects_col=None, context_cols=[], **XES), mask=[1, 1, 0, 0, 1])
    rc = pd.read_parquet(f"{d}/receipt.parquet")
    out["Receipt (WABO)"] = dict(log=normalize(rc, objects_col=None, context_cols=[], **XES), mask=[1, 1, 0, 0, 1])
    return out


def load_models(mdir, prefix):
    ms = []
    for f in sorted(glob.glob(os.path.join(mdir, f"{prefix}_*.pt"))):
        ck = torch.load(f, weights_only=False)
        m = QGNNIDP(ModelConfig(**ck["cfg"])); m.load_state_dict(ck["state"]); m.eval()
        ms.append((m, ck.get("threshold", 0.5)))
    return ms


@torch.no_grad()
def nn_pred(m, g):
    o = m(g)
    return torch.sigmoid(o["logit_exist"]).numpy(), torch.softmax(o["logit_cat"], 1).numpy()


def shallow_pred(b, g):
    p, pc = b.predict([g])
    pc = pc * g.cat_mask.numpy()[None, :]
    return p, pc


def prf(y, yhat):
    tp = int((y & yhat).sum()); fp = int((~y & yhat).sum()); fn = int((y & ~yhat).sum())
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return dict(precisao=pr, revocacao=rc, f1=2 * pr * rc / max(pr + rc, 1e-9), tp=tp, fp=fp, fn=fn)


def rtfmp_setup(log, gold, with_model=True):
    pre = [(b, a) for a, bs in gold["precondicoes_modelo"].items() for b in bs]          # (precondição, atividade)
    labels = {tuple(p): 0 for p in gold["transitivas_em_excesso"]}
    if not with_model:
        labels.update({p: 0 for p in pre})
    order = log.groupby("activity")["timestamp"].mean().rank()
    rev = set()
    for c in gold["causais_entre_pares"]:
        a, b = sorted(c["par"], key=lambda x: order[x])      # direção canônica: a mais cedo -> a mais tarde
        labels[(a, b)] = 1; rev.add((b, a))
    g = build_graph(log, pre if with_model else [], [], labels, name="RTFMP", cat_mask=[1, 1, 0, 0, 1])
    A, c = g.activities, g.cand.numpy()
    R = g.pair_x[:, IR].numpy()
    y = g.y_exist.numpy().astype(bool)
    unl = np.array([(not y[k]) and ((A[c[0, k]], A[c[1, k]]) in rev or (0.85 <= R[k] < 0.99 and g.support[k] >= 100))
                    for k in range(c.shape[1])])
    return g, y, unl


def rank_metrics(y, unl, p):
    k = ~unl
    return dict(auc_pr=float(average_precision_score(y[k], p[k])), auc_roc=float(roc_auc_score(y[k], p[k])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_real"); ap.add_argument("--models", default="results_v3/modelos")
    ap.add_argument("--prefix", default="GNN-IDP_v3"); ap.add_argument("--v2", default="results_v2/modelo_GNN-IDP_v2.pt")
    ap.add_argument("--out", default="results_real")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logs = load_logs(a.data)
    gnn = load_models(a.models, a.prefix)
    sh = {nm: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(a.models, f"{nm}_*.pkl")))]
          for nm in ("Raso", "Rasomais")}
    ck = torch.load(a.v2, weights_only=False)
    m2 = QGNNIDP(ModelConfig(**ck["cfg"])); m2.load_state_dict(ck["state"]); m2.eval()
    thr_ens = float(np.mean([t for _, t in gnn]))
    R = {}

    # ---------------- RTFMP com gabarito ----------------
    gold = json.load(open(os.path.join(a.data, "rtfmp_gold.json")))
    log = logs["RTFMP"]["log"]
    im_cache = {}
    for proto, with_model in (("com modelo normativo", True), ("sem modelo normativo", False)):
        g, y, unl = rtfmp_setup(log, gold, with_model)
        k = ~unl
        res = dict(n_candidatos=int(len(y)), n_positivos=int(y.sum()), n_nao_rotulados=int(unl.sum()), metodos={})
        def add(nm, runs):       # runs: lista de (p, limiar)
            ms = []
            for p, t in runs:
                m = dict(rank_metrics(y, unl, p), **prf(y[k], (p >= t)[k]))
                h = prf(y[k], (p >= 0.5)[k])
                top = np.argsort(-p[k])[: int(y[k].sum())]
                m.update(precisao_05=h["precisao"], revocacao_05=h["revocacao"], f1_05=h["f1"], r_precisao=float(y[k][top].mean()))
                ms.append(m)
            res["metodos"][nm] = {q: [float(np.mean([m[q] for m in ms])), float(np.std([m[q] for m in ms], ddof=1)) if len(ms) > 1 else 0.0]
                                  for q in ("auc_pr", "auc_roc", "precisao", "revocacao", "f1", "precisao_05", "revocacao_05", "f1_05", "r_precisao")}
            res["metodos"][nm]["n"] = len(ms)
        add("Estatístico R (limiar 0,99)", [(g.pair_x[:, IR].numpy(), 0.99)])
        add("Estatístico LD (limiar 0,99)", [(g.pair_x[:, ILD].numpy(), 0.99)])
        add("Inductive Miner", [(im_scores(log, g.activities, g.cand.numpy()), 0.5)])
        add("Raso", [(shallow_pred(b["model"], g)[0], b["threshold"]) for b in sh["Raso"]])
        add("Raso+", [(shallow_pred(b["model"], g)[0], b["threshold"]) for b in sh["Rasomais"]])
        add("GNN-IDP v2 (1 semente)", [(nn_pred(m2, g)[0], 0.5)])
        P = [nn_pred(m, g) for m, _ in gnn]
        add("GNN-IDP v3", [(p, t) for (p, _), (_, t) in zip(P, gnn)])
        pe, pce = np.mean([p for p, _ in P], 0), np.mean([pc for _, pc in P], 0)
        add("GNN-IDP v3 (ensemble)", [(pe, thr_ens)])
        A, c = g.activities, g.cand.numpy()
        rows = []
        for i in np.argsort(-pe):
            rows.append(dict(fonte=A[c[0, i]], alvo=A[c[1, i]], p=round(float(pe[i]), 3), detectado=bool(pe[i] >= thr_ens),
                             categoria=CAT_CODES[int(pce[i].argmax())] + " " + CATEGORIES[int(pce[i].argmax())],
                             gabarito=("não rotulado" if unl[i] else ("—" if not y[i] else CAT_CODES[int(g.y_cat[i])])),
                             R=round(float(g.pair_x[i, IR]), 3), LD=round(float(g.pair_x[i, ILD]), 3),
                             exclusividade=round(float(g.pair_x[i, IEX]), 3), suporte=int(g.support[i])))
        cat = pd.DataFrame(rows)
        cat.to_csv(os.path.join(a.out, f"rtfmp_catalogo_{'com' if with_model else 'sem'}_modelo.csv"), index=False)
        pos = cat[cat.gabarito.str.startswith("C")]
        res["acerto_categoria_nos_positivos_detectados"] = float((pos[pos.detectado].categoria.str[:2] == pos[pos.detectado].gabarito).mean()) if pos.detectado.any() else None
        res["limiar_ensemble"] = thr_ens
        R[f"RTFMP ({proto})"] = res
        print(f"\n== RTFMP {proto}: {res['n_candidatos']} candidatos, {res['n_positivos']} positivos, {res['n_nao_rotulados']} não rotulados")
        for nm, m in res["metodos"].items():
            print(f"  {nm:32s} AP {m['auc_pr'][0]:.3f}±{m['auc_pr'][1]:.3f}  P {m['precisao'][0]:.2f} R {m['revocacao'][0]:.2f} F1 {m['f1'][0]:.2f} | limiar 0,5: P {m['precisao_05'][0]:.2f} R {m['revocacao_05'][0]:.2f} F1 {m['f1_05'][0]:.2f} | R-prec {m['r_precisao'][0]:.2f}")
        print(cat.head(22).to_string(index=False))

    # ---------------- logs sem gabarito ----------------
    for name, spec in logs.items():
        log = spec["log"]
        t = time.time()
        em = [] if name == "RTFMP" else dfg_edges(log)
        if name == "RTFMP":
            em = [(b, x) for x, bs in gold["precondicoes_modelo"].items() for b in bs]
        g = build_graph(log, em, [], {}, name=name, cat_mask=spec["mask"])
        tb = time.time() - t
        t = time.time(); P = [nn_pred(m, g) for m, _ in gnn]; ti = (time.time() - t) / len(gnn)
        pe, pce = np.mean([p for p, _ in P], 0), np.mean([pc for _, pc in P], 0)
        A, c = g.activities, g.cand.numpy()
        det = pe >= thr_ens
        cats = np.bincount(pce[det].argmax(1), minlength=5) if det.any() else np.zeros(5, int)
        rows = [dict(fonte=A[c[0, i]], alvo=A[c[1, i]], p=round(float(pe[i]), 3),
                     categoria=CAT_CODES[int(pce[i].argmax())] + " " + CATEGORIES[int(pce[i].argmax())],
                     R=round(float(g.pair_x[i, IR]), 3), LD=round(float(g.pair_x[i, ILD]), 3),
                     exclusividade=round(float(g.pair_x[i, IEX]), 3), suporte=int(g.support[i])) for i in np.argsort(-pe) if det[i]]
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"catalogo_{name.split()[0].lower()}_{name.split()[1] if ' ' in name else ''}.csv".replace("_.csv", ".csv").replace("(", "").replace(")", "")), index=False)
        Rr = g.pair_x[:, IR].numpy()
        R[name] = dict(casos=int(log.case_id.nunique()), eventos=int(len(log)), atividades=len(A), arestas_modelo=len(em),
                       candidatos=int(len(pe)), detectados=int(det.sum()), por_categoria={CAT_CODES[k]: int(v) for k, v in enumerate(cats)},
                       detectados_com_R_ge_099=int((det & (Rr >= 0.99)).sum()), pares_R_ge_099=int(((Rr >= 0.99) & (g.support >= 100)).sum()),
                       tempo_grafo_s=round(tb, 1), tempo_inferencia_ms=round(1000 * ti, 1), top=rows[:8])
        print(f"\n== {name}: {R[name]['casos']} casos, {R[name]['eventos']} eventos, {len(A)} atividades, {len(pe)} candidatos, "
              f"{int(det.sum())} detectados {R[name]['por_categoria']}, grafo {tb:.1f}s, inferência {1000 * ti:.0f} ms")
        for r in rows[:8]:
            print("   ", r)
    json.dump(R, open(os.path.join(a.out, "resultados_reais.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
