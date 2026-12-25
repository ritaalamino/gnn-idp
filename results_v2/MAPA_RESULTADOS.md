# Mapa de resultados — iteração 1 → iteração 2

Teste novo: 40 processos, 25.303 pares candidatos, 391 positivos. Validação: 20 processos. 10 sementes
(ablações e 56 processos: 5). Limiar escolhido na validação. Tabelas completas no artigo (v2).

## Detecção

| Método | AUC-PR | Precisão | Revocação | F1 |
|---|---|---|---|---|
| Estatístico R | 0,034 | 0,069 | 0,596 | 0,124 |
| Estatístico LD | 0,018 | 0,021 | 0,939 | 0,041 |
| Inductive Miner (novo) | 0,017 | 0,023 | 0,182 | 0,041 |
| Raso | 0,901 ± 0,005 | 0,959 | 0,752 | 0,843 ± 0,008 |
| Raso+ | 0,985 ± 0,004 | 0,963 | 0,958 | 0,961 ± 0,007 |
| GNN-IDP v1 | 0,969 ± 0,005 | 0,887 | 0,922 | 0,904 ± 0,009 |
| **GNN-IDP v2** | **0,987 ± 0,001** | 0,953 | 0,933 | 0,943 ± 0,007 |
| QGNN-IDP v2 | 0,987 ± 0,002 | 0,962 | 0,931 | 0,946 ± 0,008 |
| Raso+ (56 processos de treino) | 0,992 ± 0,002 | 0,986 | 0,954 | 0,970 ± 0,008 |
| GNN-IDP v2 (56 processos de treino) | 0,994 ± 0,001 | 0,968 | 0,954 | 0,961 ± 0,008 |

## AUC-PR por categoria

| Método | C1 Seq. | C2 Causal | C3 Context. | C4 Estrut. | C5 Comport. |
|---|---|---|---|---|---|
| Raso+ | 0,996 | 0,901 | 0,771 | 1,000 | 0,988 |
| GNN-IDP v1 | 0,994 | 0,778 | 0,769 | 0,997 | 0,928 |
| GNN-IDP v2 | 0,999 | 0,925 | 0,857 | 1,000 | 0,985 |
| QGNN-IDP v2 | 0,999 | 0,930 | 0,861 | 1,000 | 0,983 |

## O que mudou e quanto pesou (ablação da v2, AUC-PR)

| Variante | AUC-PR | Leitura |
|---|---|---|
| v2 completa | 0,987 | |
| sem codificação por partes e sem reponderação | 0,973 | é daqui que vem a maior parte do ganho (precisão 0,874 → 0,953) |
| sem evidência mediada pelo grafo | 0,987 | não muda a média; reduz a variância em C3 (desvio 0,248 → 0,038) |
| sem estatísticas de par | 0,842 | na v1 a mesma ablação dava 0,174: a evidência lida do grafo recupera quase tudo |
| grafo homogêneo | 0,913 | C3 cai para 0,062 e C4 para 0,112 |

## Hipóteses

- H1: v2 > Raso (+0,086 AUC-PR, p < 0,001). Contra o Raso+: empate em AUC-PR (+0,003, p = 0,07), F1 menor (−0,018,
  p < 0,001, por revocação), classificação perfeita (F1 macro 1,000 contra 0,988) e melhor em C3 (p = 0,018).
- H2: nula de novo, agora com 10 sementes e 391 positivos (Δ AUC-PR = −0,001, p = 0,50; λ final 0,43 ± 0,04).

## Robustez (AUC-PR por taxa de violação: 0% / 5% / 10% / 20% / 30%)

- GNN-IDP v2: 0,902 / 0,987 / 0,979 / 0,904 / 0,776
- Raso+:      0,885 / 0,987 / 0,965 / 0,909 / 0,896
- Classificação (F1 macro) a 20% e 30%: v2 0,999 e 0,941; Raso+ 0,692 e 0,694.

## No teste original (6 processos, 59 positivos)

v1 0,971, v2 0,971, Raso+ 0,968: o teste pequeno não separava os métodos.
