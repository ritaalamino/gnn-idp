"""Consolida results/resultados.json em tabelas Markdown (média ± desvio) e figura de H2."""
from __future__ import annotations

import json, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qgnn_idp.data.synthetic import CATEGORIES, CAT_CODES

out = sys.argv[1] if len(sys.argv) > 1 else "results"
R = json.load(open(os.path.join(out, "resultados.json")))
by = defaultdict(list)
for r in R:
    by[r["variante"]].append(r)
ORDER = ["Estatístico R", "Estatístico LD", "Raso", "Raso+", "GNN-IDP", "QGNN-IDP",
         "GNN-IDP sem evidência de par", "GNN-IDP homogêneo", "GNN-IDP sem R-GCN"]
ORDER = [v for v in ORDER if v in by]


def ms(vals, k=3):
    vals = np.asarray(vals, float)
    return f"{vals.mean():.{k}f}" if len(vals) == 1 else f"{vals.mean():.{k}f} ± {vals.std(ddof=1):.{k}f}"


def col(v, f):
    return [f(r) for r in by[v]]


L = ["# Resultados — dados sintéticos com gabarito exato", "",
     f"Sementes por configuração: {len(by.get('GNN-IDP', []))} (métodos estatísticos são determinísticos). "
     "Partição por processo: 28 treino / 6 validação / 6 teste; limiar escolhido na validação (máx. F1).", "",
     "## Detecção de dependências (H1 e ablação)", "",
     "| Método | AUC-PR | AUC-ROC | Precisão | Revocação | F1 | F1 macro (categoria) |",
     "|---|---|---|---|---|---|---|"]
for v in ORDER:
    d = lambda k: ms(col(v, lambda r: r["deteccao"][k]))
    cm = ms(col(v, lambda r: r["classificacao"]["f1_macro"])) if "classificacao" in by[v][0] else "—"
    L.append(f"| {v} | {d('auc_pr')} | {d('auc_roc')} | {d('precisao')} | {d('revocacao')} | {d('f1')} | {cm} |")

L += ["", "## AUC-PR de detecção por categoria DI-PO", "",
      "| Método | " + " | ".join(f"{CAT_CODES[c]} {CATEGORIES[c]}" for c in range(5)) + " |",
      "|---|" + "---|" * 5]
for v in ORDER:
    L.append(f"| {v} | " + " | ".join(ms(col(v, lambda r: r["por_categoria"][str(c)]["auc_pr"]))
                                      for c in range(5)) + " |")


def paired(a, b, f):
    x, y = np.array(col(a, f)), np.array(col(b, f))
    t = stats.ttest_rel(y, x)
    w = stats.wilcoxon(y, x) if np.any(y != x) else None
    return y.mean() - x.mean(), t.pvalue, (w.pvalue if w else 1.0)


if "QGNN-IDP" in by and "GNN-IDP" in by:
    L += ["", "## H2 — QGNN-IDP vs GNN-IDP (testes pareados por semente)", "",
          "| Métrica | Δ (QGNN − GNN) | p (t pareado) | p (Wilcoxon) |", "|---|---|---|---|"]
    mets = [("AUC-PR global", lambda r: r["deteccao"]["auc_pr"]),
            ("F1 global", lambda r: r["deteccao"]["f1"]),
            ("F1 macro classificação", lambda r: r["classificacao"]["f1_macro"])]
    mets += [(f"AUC-PR {CAT_CODES[c]} {CATEGORIES[c]}", (lambda c: lambda r: r["por_categoria"][str(c)]["auc_pr"])(c))
             for c in range(5)]
    for nm, f in mets:
        d, pt, pw = paired("GNN-IDP", "QGNN-IDP", f)
        L.append(f"| {nm} | {d:+.4f} | {pt:.3f} | {pw:.3f} |")
    lam = col("QGNN-IDP", lambda r: r["lambda_final"])
    L += ["", f"λ aprendido ao final (Eq. 6.7): {ms(lam)}. "
          "Com 5 sementes o menor p bilateral possível no Wilcoxon é 0,0625; leia como evidência exploratória."]

if "GNN-IDP" in by and "Raso+" in by:
    L += ["", "## H1 — GNN-IDP vs Raso+ (melhor referência)", ""]
    for nm, f in [("AUC-PR", lambda r: r["deteccao"]["auc_pr"]), ("F1 macro", lambda r: r["classificacao"]["f1_macro"])]:
        x, y = np.array(col("Raso+", f)), np.array(col("GNN-IDP", f))
        L.append(f"- {nm}: Δ = {y.mean() - x.mean():+.4f} (t de Welch p = {stats.ttest_ind(y, x, equal_var=False).pvalue:.3f})")

L += ["", "## Desempenho computacional (Seção 4.6.3)", "",
      "| Variante | Parâmetros | Treino (s) | Épocas | Inferência (ms/log) |", "|---|---|---|---|---|"]
for v in ORDER:
    if "tempo_treino_s" in by[v][0]:
        L.append(f"| {v} | {by[v][0]['n_parametros']:,} | {ms(col(v, lambda r: r['tempo_treino_s']), 0)} | "
                 f"{ms(col(v, lambda r: r['epocas']), 0)} | {ms(col(v, lambda r: 1000 * r['inferencia_s_por_log']), 1)} |")

if "GNN-IDP" in by:
    cm = np.sum([np.array(r["classificacao"]["confusao"]) for r in by["GNN-IDP"]], 0)
    L += ["", "## Matriz de confusão do GNN-IDP (soma das sementes; linhas = gabarito)", "",
          "| | " + " | ".join(CAT_CODES) + " |", "|---|" + "---|" * 5]
    for c in range(5):
        L.append(f"| {CAT_CODES[c]} | " + " | ".join(str(int(x)) for x in cm[c]) + " |")

open(os.path.join(out, "RESULTADOS.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

# figura: AUC-PR por categoria, GNN-IDP vs QGNN-IDP (média ± desvio)
if "QGNN-IDP" in by:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=150)
    x = np.arange(5)
    w = 0.36
    for k, (v, c) in enumerate([("GNN-IDP", "#257de0"), ("QGNN-IDP", "#f47230")]):
        m = [np.mean(col(v, lambda r: r["por_categoria"][str(i)]["auc_pr"])) for i in range(5)]
        s = [np.std(col(v, lambda r: r["por_categoria"][str(i)]["auc_pr"]), ddof=1) for i in range(5)]
        ax.bar(x + (k - 0.5) * (w + 0.02), m, w, yerr=s, color=c, label=v, capsize=3,
               error_kw=dict(ecolor="#555", lw=1))
    ax.set_xticks(x, [f"{CAT_CODES[i]}\n{CATEGORIES[i]}" for i in range(5)], fontsize=8)
    ax.set_ylabel("AUC-PR (teste)", fontsize=9)
    lo = min(0.5, ax.get_ylim()[0])
    ax.set_ylim(lo, 1.02)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("H2: AUC-PR por categoria DI-PO (média ± desvio entre sementes)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "h2_auc_pr_por_categoria.png"))
