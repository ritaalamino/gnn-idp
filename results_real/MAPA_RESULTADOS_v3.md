# Mapa de resultados — iteração 3 e logs reais

## Sintético

Benchmark B (novo): tamanho variável (6 a 24 blocos), ruído sorteado por processo (violações de 0 a 30%),
retrabalho, e 40% dos processos sem objetos e 40% sem contexto. Teste: 40 processos, 267 positivos.

| Método | AUC-PR no B | F1 no B | AUC-PR no A (teste da iteração 2) |
|---|---|---|---|
| Estatísticas R / LD / Inductive Miner | ≤ 0,035 | ≤ 0,121 | ≤ 0,034 |
| Raso+ treinado no B | 0,965 ± 0,008 | 0,878 | 0,943 |
| Raso+ treinado no A | 0,887 | 0,765 | 0,983 |
| GNN-IDP-2 treinado no A | 0,865 | 0,801 | 0,988 |
| GNN-IDP-3 treinado no B (decodificador completo) | **0,976 ± 0,004** | 0,911 | 0,980 |
| GNN-IDP-3T treinado no B (decodificador só com evidência de par) | 0,965 ± 0,006 | 0,896 | 0,972 |
| GNN-IDP-3T, ensemble de 10 sementes | 0,969 | 0,902 | 0,975 |
| QGNN-IDP-3T | 0,963 | 0,896 | 0,974 |

- Robustez (AUC-PR com 30% de violações): GNN-IDP-2 0,788 → GNN-IDP-3 0,970 / 3T 0,967; Raso+ (B) 0,924.
- Categoria Estrutural no B: GNN 1,000; Raso+ 0,095 (só 14 exemplos no treino).
- H2 (terceiro teste): Δ = −0,006, p = 0,10. Nula de novo.

## RTFMP (150.370 casos; modelos treinados só em sintético, sem retreino)

Com o modelo normativo dado: 88 candidatos, 9 positivos (7 transitivas + 2 causais), 8 não rotulados.

| Método | AUC-PR | P / R / F1 no limiar transferido | P / R / F1 em 0,5 |
|---|---|---|---|
| Estatístico R ≥ 0,99 (definiu o gabarito sequencial) | 0,855 | 1,00 / 0,78 / 0,88 | — |
| Estatístico LD ≥ 0,99 | 0,620 | 0,71 / 0,56 / 0,63 | — |
| Inductive Miner | 0,176 | 0,40 / 0,22 / 0,29 | — |
| Raso | 0,659 ± 0,161 | 0,58 / 0,78 / 0,66 | 0,46 / 0,81 / 0,58 |
| Raso+ | 0,692 ± 0,115 | 0,48 / 0,64 / 0,55 | 0,50 / 0,69 / 0,58 |
| GNN-IDP-3 (ensemble de 5) | 0,770 | 0,00 / 0,00 / 0,00 | 0,75 / 0,33 / 0,46 |
| GNN-IDP-3T (ensemble de 10) | 0,595 | 0,33 / 0,11 / 0,17 | 0,78 / 0,78 / 0,78 |

- 8 dos 9 positivos ficam entre os 16 primeiros de 88; categoria correta em todos os detectados.
- A exclusão Payment → Send for Credit Collection aparece em 4º lugar, como Causal, sem ontologia.
- O limiar aprendido no sintético (0,88) é rígido demais: as 7 transitivas ficam entre 0,44 e 0,85.
- Falsos positivos: Send Fine → Payment e Insert Fine Notification → Payment.
- Não detectada: a alternativa Appeal to Judge / Appeal to Prefecture.

Sem modelo normativo (110 candidatos, 31 positivos): ensemble 3T 0,785; Raso+ 0,826; R 0,977.

## Logs sem gabarito (limiar transferido, ensemble 3T)

| Log | Casos | Eventos | Candidatos | Marcados | Observação |
|---|---|---|---|---|---|
| BPIC 2012 | 13.087 | 164.506 | 426 | 34 | todos Sequencial, todos com R = 1,000 |
| BPIC 2017 (ofertas) | 31.509 | 193.849 | 39 | 0 | nem a categoria Estrutural dispara |
| Helpdesk | 4.580 | 21.348 | 169 | 0 | |
| Receipt (WABO) | 1.434 | 8.577 | 673 | 1 | |

Catálogos completos em `results_real/*.csv`.
