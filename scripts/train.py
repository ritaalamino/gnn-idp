"""Treina um modelo a partir de configuração declarativa (RNF1).

  python scripts/train.py --config configs/qgnn_idp.yaml --seed 0 --out results/meu_modelo.pt
"""
import argparse, os, sys, warnings, yaml, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from qgnn_idp.data.synthetic import generate_corpus
from qgnn_idp.data.graph_builder import build_graph
from qgnn_idp.prediction.model import ModelConfig
from qgnn_idp.train import train_model

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n-proc", type=int, default=40); ap.add_argument("--out", default="results/modelo.pt")
a = ap.parse_args()
cfg = ModelConfig(**yaml.safe_load(open(a.config)))
gs = [build_graph(p.log, p.model_edges, p.domain_edges, p.labels, name=p.name)
      for p in generate_corpus(a.n_proc, base_seed=100)]
k = int(0.85 * len(gs))
model, _ = train_model(cfg, gs[:int(0.7 * len(gs))], gs[int(0.7 * len(gs)):k], seed=a.seed, verbose=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
torch.save(dict(cfg=cfg.dict(), state=model.state_dict()), a.out)
print("modelo salvo em", a.out)
