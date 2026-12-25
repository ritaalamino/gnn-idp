# Resultados — dados sintéticos com gabarito exato

Sementes por configuração: 5 (métodos estatísticos são determinísticos). Partição por processo: 28 treino / 6 validação / 6 teste; limiar escolhido na validação (máx. F1).

## Detecção de dependências (H1 e ablação)

| Método | AUC-PR | AUC-ROC | Precisão | Revocação | F1 | F1 macro (categoria) |
|---|---|---|---|---|---|---|
| Estatístico R | 0.037 | 0.762 | 0.071 | 0.593 | 0.126 | — |
| Estatístico LD | 0.017 | 0.583 | 0.021 | 0.983 | 0.041 | — |
| Raso | 0.891 ± 0.009 | 0.992 ± 0.001 | 0.922 ± 0.049 | 0.769 ± 0.019 | 0.838 ± 0.016 | 0.987 ± 0.000 |
| Raso+ | 0.966 ± 0.010 | 0.994 ± 0.009 | 0.982 ± 0.013 | 0.905 ± 0.009 | 0.942 ± 0.008 | 0.987 ± 0.000 |
| GNN-IDP | 0.965 ± 0.011 | 0.999 ± 0.000 | 0.861 ± 0.020 | 0.936 ± 0.044 | 0.896 ± 0.013 | 0.995 ± 0.007 |
| QGNN-IDP | 0.956 ± 0.021 | 0.999 ± 0.000 | 0.826 ± 0.038 | 0.936 ± 0.035 | 0.876 ± 0.022 | 0.987 ± 0.000 |
| GNN-IDP sem evidência de par | 0.174 ± 0.072 | 0.859 ± 0.047 | 0.331 ± 0.178 | 0.166 ± 0.111 | 0.189 ± 0.061 | 0.637 ± 0.143 |
| GNN-IDP homogêneo | 0.863 ± 0.016 | 0.996 ± 0.001 | 0.797 ± 0.037 | 0.749 ± 0.033 | 0.771 ± 0.017 | 0.995 ± 0.007 |
| GNN-IDP sem R-GCN | 0.971 ± 0.008 | 0.999 ± 0.000 | 0.858 ± 0.030 | 0.946 ± 0.047 | 0.898 ± 0.014 | 0.990 ± 0.006 |

## AUC-PR de detecção por categoria DI-PO

| Método | C1 Sequencial | C2 Causal | C3 Contextual | C4 Estrutural | C5 Comportamental |
|---|---|---|---|---|---|
| Estatístico R | 0.014 | 0.004 | 0.015 | 0.020 | 0.013 |
| Estatístico LD | 0.005 | 0.004 | 0.002 | 0.001 | 0.007 |
| Raso | 0.986 ± 0.028 | 0.841 ± 0.009 | 0.042 ± 0.006 | 0.257 ± 0.106 | 0.961 ± 0.008 |
| Raso+ | 0.997 ± 0.004 | 0.888 ± 0.007 | 0.685 ± 0.049 | 1.000 ± 0.000 | 0.986 ± 0.003 |
| GNN-IDP | 0.970 ± 0.021 | 0.811 ± 0.031 | 0.554 ± 0.235 | 0.989 ± 0.026 | 0.929 ± 0.039 |
| QGNN-IDP | 0.990 ± 0.015 | 0.808 ± 0.048 | 0.569 ± 0.224 | 1.000 ± 0.000 | 0.907 ± 0.045 |
| GNN-IDP sem evidência de par | 0.020 ± 0.007 | 0.030 ± 0.021 | 0.220 ± 0.261 | 0.803 ± 0.126 | 0.022 ± 0.019 |
| GNN-IDP homogêneo | 0.959 ± 0.046 | 0.778 ± 0.078 | 0.076 ± 0.018 | 0.096 ± 0.024 | 0.843 ± 0.029 |
| GNN-IDP sem R-GCN | 0.992 ± 0.009 | 0.855 ± 0.030 | 0.657 ± 0.120 | 1.000 ± 0.000 | 0.945 ± 0.014 |

## H2 — QGNN-IDP vs GNN-IDP (testes pareados por semente)

| Métrica | Δ (QGNN − GNN) | p (t pareado) | p (Wilcoxon) |
|---|---|---|---|
| AUC-PR global | -0.0095 | 0.116 | 0.062 |
| F1 global | -0.0194 | 0.225 | 0.312 |
| F1 macro classificação | -0.0076 | 0.077 | 0.250 |
| AUC-PR C1 Sequencial | +0.0206 | 0.060 | 0.125 |
| AUC-PR C2 Causal | -0.0024 | 0.874 | 0.812 |
| AUC-PR C3 Contextual | +0.0152 | 0.903 | 1.000 |
| AUC-PR C4 Estrutural | +0.0114 | 0.374 | 1.000 |
| AUC-PR C5 Comportamental | -0.0216 | 0.213 | 0.312 |

λ aprendido ao final (Eq. 6.7): 0.498 ± 0.017. Com 5 sementes o menor p bilateral possível no Wilcoxon é 0,0625; leia como evidência exploratória.

## H1 — GNN-IDP vs Raso+ (melhor referência)

- AUC-PR: Δ = -0.0009 (t de Welch p = 0.901)
- F1 macro: Δ = +0.0077 (t de Welch p = 0.070)

## Desempenho computacional (Seção 4.6.3)

| Variante | Parâmetros | Treino (s) | Épocas | Inferência (ms/log) |
|---|---|---|---|---|
| GNN-IDP | 180,424 | 95 ± 9 | 95 ± 14 | 8.0 ± 1.4 |
| QGNN-IDP | 180,700 | 119 ± 38 | 102 ± 30 | 9.6 ± 2.1 |
| GNN-IDP sem evidência de par | 176,584 | 68 ± 35 | 74 ± 39 | 7.6 ± 1.6 |
| GNN-IDP homogêneo | 180,424 | 101 ± 19 | 91 ± 11 | 7.8 ± 1.7 |
| GNN-IDP sem R-GCN | 98,312 | 89 ± 20 | 118 ± 27 | 6.3 ± 0.6 |

## Matriz de confusão do GNN-IDP (soma das sementes; linhas = gabarito)

| | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| C1 | 60 | 0 | 0 | 0 | 0 |
| C2 | 0 | 58 | 0 | 0 | 2 |
| C3 | 0 | 0 | 30 | 0 | 0 |
| C4 | 0 | 0 | 0 | 25 | 0 |
| C5 | 0 | 0 | 0 | 0 | 120 |
