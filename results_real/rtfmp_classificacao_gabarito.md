Tabela - Classificação por categoria dos pares do gabarito do RTFMP, com o modelo normativo dado (88 candidatos, 9 positivos: 7 C1 Sequencial, 2 C2 Causal)

| Método | Agregação | Acerto | F1 macro | F1 C1 | F1 C2 | Detectados (limiar transferido) | Acerto | F1 macro | Detectados (limiar 0,5) | Acerto | F1 macro |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Raso | sementes (n = 10) | 0,889 ± 0,000 | 0,800 ± 0,000 | 0,933 ± 0,000 | 0,667 ± 0,000 | 7,0 ± 2,2 | 1,000 ± 0,000 | 1,000 ± 0,000 | 7,3 ± 2,2 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| Raso | ensemble | 0,889 | 0,800 | 0,933 | 0,667 | 1 | 1,000 | 1,000 | 8 | 1,000 | 1,000 |
| Raso+ | sementes (n = 10) | 0,333 ± 0,000 | 0,325 ± 0,000 | 0,400 ± 0,000 | 0,250 ± 0,000 | 5,8 ± 2,1 | 0,314 ± 0,040 | 0,477 ± 0,044 | 6,2 ± 2,2 | 0,291 ± 0,016 | 0,451 ± 0,019 |
| Raso+ | ensemble | 0,333 | 0,325 | 0,400 | 0,250 | 6 | 0,333 | 0,500 | 7 | 0,286 | 0,444 |
| GNN-IDP-3 | sementes (n = 5) | 0,978 ± 0,050 | 0,972 ± 0,062 | 0,985 ± 0,034 | 0,960 ± 0,089 | 0,2 ± 0,4 | 1,000 ± 0,000 | 1,000 ± 0,000 | 2,8 ± 2,8 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| GNN-IDP-3 | ensemble | 1,000 | 1,000 | 1,000 | 1,000 | 0 | – | – | 3 | 1,000 | 1,000 |
| GNN-IDP-3T | sementes (n = 10) | 0,956 ± 0,107 | 0,945 ± 0,121 | 0,966 ± 0,086 | 0,924 ± 0,162 | 2,3 ± 2,7 | 1,000 ± 0,000 | 1,000 ± 0,000 | 6,5 ± 1,6 | 1,000 ± 0,000 | 1,000 ± 0,000 |
| GNN-IDP-3T | ensemble | 1,000 | 1,000 | 1,000 | 1,000 | 1 | 1,000 | 1,000 | 7 | 1,000 | 1,000 |

Média ± desvio padrão entre sementes. Categoria prevista: argmax das probabilidades de categoria, com a máscara de prontidão evidencial do log (C1, C2 e C5). F1 macro: média sobre as categorias presentes no gabarito do subconjunto avaliado. Nas colunas de pares detectados, sementes sem nenhum par do gabarito detectado ficam fora da média. Ensemble: média das probabilidades das sementes; limiar transferido do ensemble = média dos limiares.
