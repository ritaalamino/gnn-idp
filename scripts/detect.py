"""Detecta dependências implícitas em um log e gera o catálogo (RF4–RF6).

Exemplos:
  # log sintético de demonstração (gera o log, o modelo normativo e o gabarito)
  python scripts/detect.py --demo --model results/modelo_QGNN-IDP.pt --out results/demo

  # log real em CSV (colunas: case_id, activity, timestamp, [resource], [objects], [ctx_*])
  python scripts/detect.py --log meu_log.csv --model-edges modelo.csv --mask 1,1,0,0,1 \
         --model results/modelo_GNN-IDP.pt --out results/meu_log

--mask = prontidão evidencial C1..C5 (Sequencial, Causal, Contextual, Estrutural, Comportamental):
categorias sem evidência no grafo ficam mascaradas (Seção 6.6.2).
"""
from __future__ import annotations

import argparse, os, sys, warnings
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from qgnn_idp.data.graph_builder import build_graph
from qgnn_idp.data.log_io import read_csv
from qgnn_idp.data.synthetic import generate_process, GenConfig
from qgnn_idp.prediction.model import QGNNIDP, ModelConfig
from qgnn_idp.evaluation.catalog import build_catalog


def read_pairs(path):
    if not path:
        return []
    df = pd.read_csv(path)
    return list(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--log")
    ap.add_argument("--model-edges", help="CSV (origem,destino) do modelo normativo")
    ap.add_argument("--domain-edges", help="CSV (a,b) da ontologia leve / regulação")
    ap.add_argument("--mask", default="1,1,1,1,1")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--demo-seed", type=int, default=999)
    ap.add_argument("--out", default="results/catalogo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ck = torch.load(a.model, weights_only=False)
    model = QGNNIDP(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.eval()
    mask = [bool(int(x)) for x in a.mask.split(",")]
    if a.demo:
        sp = generate_process(GenConfig(seed=a.demo_seed), name="DEMO")
        sp.log.to_csv(os.path.join(a.out, "log_demo.csv"), index=False)
        pd.DataFrame(sp.model_edges, columns=["origem", "destino"]).to_csv(
            os.path.join(a.out, "modelo_normativo.csv"), index=False)
        g = build_graph(sp.log, sp.model_edges, sp.domain_edges, sp.labels, name="DEMO", cat_mask=mask)
    else:
        log = read_csv(a.log)
        g = build_graph(log, read_pairs(a.model_edges), read_pairs(a.domain_edges), {},
                        name=os.path.basename(a.log), cat_mask=mask)
    with torch.no_grad():
        out = model(g)
    cat = build_catalog(g, out, threshold=a.threshold)
    path = os.path.join(a.out, "catalogo_dependencias.csv")
    cat.to_csv(path, index=False)
    print(f"{len(cat)} dependências acima de p={a.threshold} -> {path}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(cat.drop(columns=["vizinhos_atencao_alvo"]).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
