"""Classificação por categoria dos pares do gabarito do RTFMP (protocolo com modelo normativo).

Para Raso, Raso+, GNN-IDP-3 (decodificador com embeddings) e GNN-IDP-3T (sem embeddings), por semente
e no ensemble (média das probabilidades; limiar = média dos limiares transferidos):
  acerto e F1 macro sobre os 9 pares do gabarito; o mesmo só nos pares detectados no limiar
  transferido e no limiar 0,5.

A categoria prevista é o argmax das probabilidades de categoria, com a máscara de prontidão
evidencial do log (C1, C2 e C5 disponíveis). O F1 macro é a média sobre as categorias presentes no
gabarito do subconjunto avaliado; a variante da Tabela 9.5 (média sobre as cinco categorias) também
é gravada no JSON.

  python scripts/rtfmp_categoria.py --out results_real
"""
from __future__ import annotations
import argparse, glob, json, os, pickle, sys, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from sklearn.metrics import f1_score, confusion_matrix
from qgnn_idp.data.log_io import normalize
from qgnn_idp.data.synthetic import CATEGORIES, CAT_CODES
from scripts.eval_real_logs import XES, load_models, nn_pred, shallow_pred, rtfmp_setup

N_CAT = len(CAT_CODES)


def cls(yt, yp):
    """yt, yp: categorias (inteiros) dos pares avaliados."""
    if len(yt) == 0:
        return dict(n=0, acerto=np.nan, f1_macro=np.nan, f1_macro_5=np.nan, f1_C1=np.nan, f1_C2=np.nan,
                    confusao=np.zeros((N_CAT, N_CAT), int).tolist())
    pres = sorted(set(yt.tolist()))
    per = f1_score(yt, yp, average=None, labels=list(range(N_CAT)), zero_division=0)
    return dict(n=int(len(yt)), acerto=float((yt == yp).mean()),
                f1_macro=float(np.mean([per[c] for c in pres])), f1_macro_5=float(per.mean()),
                f1_C1=float(per[0]) if 0 in pres else np.nan, f1_C2=float(per[1]) if 1 in pres else np.nan,
                confusao=confusion_matrix(yt, yp, labels=list(range(N_CAT))).tolist())


def evaluate(p, pc, thr, y, ycat):
    yp = pc.argmax(1)
    out = {}
    for nome, sel in (("gabarito", y), ("detectados_limiar_transferido", y & (p >= thr)), ("detectados_limiar_05", y & (p >= 0.5))):
        out[nome] = cls(ycat[sel], yp[sel])
    out["limiar"] = float(thr)
    out["categoria_prevista"] = [CAT_CODES[int(c)] for c in yp[y]]
    out["p"] = [round(float(v), 4) for v in p[y]]
    return out


def agg(runs):
    """média e desvio padrão (ddof=1) entre sementes; sementes sem par detectado ficam fora da média."""
    out = {}
    for nome in ("gabarito", "detectados_limiar_transferido", "detectados_limiar_05"):
        d = {}
        for q in ("n", "acerto", "f1_macro", "f1_macro_5", "f1_C1", "f1_C2"):
            v = np.array([r[nome][q] for r in runs], float); v = v[~np.isnan(v)]
            d[q] = [float(v.mean()) if len(v) else None, float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))]
        d["confusao_somada"] = np.sum([r[nome]["confusao"] for r in runs], 0).tolist()
        out[nome] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_real"); ap.add_argument("--models", default="results_v3/modelos")
    ap.add_argument("--out", default="results_real")
    a = ap.parse_args()
    gold = json.load(open(os.path.join(a.data, "rtfmp_gold.json")))
    log = normalize(pd.read_parquet(f"{a.data}/roadtraffic.parquet"), objects_col=None, context_cols=[], **XES)
    g, y, unl = rtfmp_setup(log, gold, with_model=True)
    ycat = g.y_cat.numpy()
    A, c = g.activities, g.cand.numpy()
    pares = [(A[c[0, k]], A[c[1, k]], CAT_CODES[int(ycat[k])]) for k in np.where(y)[0]]
    cont = {CAT_CODES[k] + " " + CATEGORIES[k]: int((ycat[y] == k).sum()) for k in range(N_CAT)}
    print(f"candidatos {len(y)}, positivos {int(y.sum())}, não rotulados {int(unl.sum())}; gabarito por categoria: {cont}")
    print("máscara de categorias do log:", g.cat_mask.numpy().astype(int).tolist())

    preds = {}
    for nm, pre in (("Raso", "Raso"), ("Raso+", "Rasomais")):
        bs = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(a.models, f"{pre}_*.pkl")))]
        preds[nm] = [(*shallow_pred(b["model"], g), b["threshold"]) for b in bs]
    for nm, pre in (("GNN-IDP-3", "v3_decodificador_com_embeddings"), ("GNN-IDP-3T", "GNN-IDP_v3")):
        preds[nm] = [(*nn_pred(m, g), t) for m, t in load_models(a.models, pre)]

    R = dict(protocolo="RTFMP com modelo normativo", n_candidatos=int(len(y)), n_positivos=int(y.sum()),
             n_nao_rotulados=int(unl.sum()), gabarito_por_categoria=cont, pares_gabarito=pares,
             mascara_categorias=g.cat_mask.numpy().astype(int).tolist(), metodos={})
    linhas, por_semente = [], []
    for nm, runs in preds.items():
        rs = [evaluate(p, pc, t, y, ycat) for p, pc, t in runs]
        ens = evaluate(np.mean([r[0] for r in runs], 0), np.mean([r[1] for r in runs], 0), float(np.mean([r[2] for r in runs])), y, ycat)
        R["metodos"][nm] = dict(n_sementes=len(rs), sementes=agg(rs), por_semente=rs, ensemble=ens)
        for s, r in enumerate(rs):
            por_semente.append(dict(metodo=nm, semente=s, limiar=round(r["limiar"], 4),
                                    **{f"{k}_{q}": r[k][q] for k in ("gabarito", "detectados_limiar_transferido", "detectados_limiar_05")
                                       for q in ("n", "acerto", "f1_macro", "f1_C1", "f1_C2")},
                                    categorias_previstas=" ".join(r["categoria_prevista"])))
        ag = R["metodos"][nm]["sementes"]
        for tipo, src in ((f"sementes (n = {len(rs)})", None), ("ensemble", ens)):
            row = dict(metodo=nm, agregacao=tipo)
            for k, ab in (("gabarito", "gab"), ("detectados_limiar_transferido", "transf"), ("detectados_limiar_05", "05")):
                for q in ("n", "acerto", "f1_macro", "f1_C1", "f1_C2"):
                    if src is None:
                        row[f"{ab}_{q}"], row[f"{ab}_{q}_dp"] = ag[k][q][0], ag[k][q][1]
                        if q == "acerto": row[f"{ab}_sementes_com_detectados"] = ag[k][q][2]
                    else:
                        row[f"{ab}_{q}"] = src[k][q]
            linhas.append(row)
    T = pd.DataFrame(linhas)
    T.to_csv(os.path.join(a.out, "rtfmp_classificacao_gabarito.csv"), index=False)
    pd.DataFrame(por_semente).to_csv(os.path.join(a.out, "rtfmp_classificacao_gabarito_por_semente.csv"), index=False)
    json.dump(R, open(os.path.join(a.out, "rtfmp_classificacao_gabarito.json"), "w"), indent=1, ensure_ascii=False)

    def f(m, s=None):
        if m is None or (isinstance(m, float) and np.isnan(m)): return "–"
        return (f"{m:.3f}" + (f" ± {s:.3f}" if s is not None and not np.isnan(s) else "")).replace(".", ",")
    md = ["Tabela - Classificação por categoria dos pares do gabarito do RTFMP, com o modelo normativo dado "
          f"({len(y)} candidatos, {int(y.sum())} positivos: " + ", ".join(f"{v} {k}" for k, v in cont.items() if v) + ")", "",
          "| Método | Agregação | Acerto | F1 macro | F1 C1 | F1 C2 | Detectados (limiar transferido) | Acerto | F1 macro | Detectados (limiar 0,5) | Acerto | F1 macro |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        e = r.agregacao == "ensemble"
        g_ = lambda k: f(r[k]) if e else f(r[k], r[k + "_dp"])
        nd = lambda ab: (f"{int(r[ab + '_n'])}" if e else f"{r[ab + '_n']:.1f} ± {r[ab + '_n_dp']:.1f}".replace(".", ","))
        md.append(f"| {r.metodo} | {r.agregacao} | {g_('gab_acerto')} | {g_('gab_f1_macro')} | {g_('gab_f1_C1')} | {g_('gab_f1_C2')} | "
                  f"{nd('transf')} | {g_('transf_acerto')} | {g_('transf_f1_macro')} | {nd('05')} | {g_('05_acerto')} | {g_('05_f1_macro')} |")
    md += ["", "Média ± desvio padrão entre sementes. Categoria prevista: argmax das probabilidades de categoria, com a máscara de prontidão "
           "evidencial do log (C1, C2 e C5). F1 macro: média sobre as categorias presentes no gabarito do subconjunto avaliado. "
           "Nas colunas de pares detectados, sementes sem nenhum par do gabarito detectado ficam fora da média. "
           "Ensemble: média das probabilidades das sementes; limiar transferido do ensemble = média dos limiares."]
    open(os.path.join(a.out, "rtfmp_classificacao_gabarito.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nSementes com ao menos um par do gabarito detectado (transferido / 0,5):")
    for nm in preds:
        ag = R["metodos"][nm]["sementes"]
        print(f"  {nm}: {ag['detectados_limiar_transferido']['acerto'][2]} / {ag['detectados_limiar_05']['acerto'][2]} de {R['metodos'][nm]['n_sementes']}")
    print("\nCategorias previstas para os pares do gabarito, na ordem:", [f"{a_}->{b_} ({c_})" for a_, b_, c_ in pares])
    for nm in preds:
        print(" ", nm, "| ensemble:", " ".join(R["metodos"][nm]["ensemble"]["categoria_prevista"]), "| p:", R["metodos"][nm]["ensemble"]["p"],
              "| limiar:", round(R["metodos"][nm]["ensemble"]["limiar"], 3))
        for s, r in enumerate(R["metodos"][nm]["por_semente"]):
            print(f"     semente {s}: {' '.join(r['categoria_prevista'])}  detectados transf {r['detectados_limiar_transferido']['n']}, 0,5 {r['detectados_limiar_05']['n']}")
        print("     confusão somada nas sementes (linhas gabarito C1, C2; colunas C1..C5):", R["metodos"][nm]["sementes"]["gabarito"]["confusao_somada"][:2])


if __name__ == "__main__":
    main()
