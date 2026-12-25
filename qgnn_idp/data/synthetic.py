"""Gerador sintético de logs com dependências implícitas plantadas (Seção 8.2).

Cada processo sintético tem:
  * um modelo normativo (blocos seq / opt / xor / and) -> arestas explícitas;
  * dependências implícitas plantadas por construção, uma família por categoria DI-PO;
  * variáveis de contexto por caso, objetos de dados (estilo OCEL) e recursos;
  * ruído configurável (violação das dependências e ruído de evento).

Convenção de pares: (i, j) ordenado, i = atividade-fonte (anterior), j = atividade
que depende de i. Códigos de categoria (Seção 6.6.2):
  0 = C1 Sequencial, 1 = C2 Causal, 2 = C3 Contextual, 3 = C4 Estrutural, 4 = C5 Comportamental
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

CATEGORIES = ["Sequencial", "Causal", "Contextual", "Estrutural", "Comportamental"]
CAT_CODES = ["C1", "C2", "C3", "C4", "C5"]


@dataclass
class GenConfig:
    n_blocks: int = 20
    n_cases: int = 800
    violation: float = 0.05      # proporção de casos que violam cada dependência plantada
    event_noise: float = 0.02    # prob. de remover / inserir evento aleatório
    p_onto: float = 0.6          # cobertura da ontologia leve sobre os pares causais
    n_onto_distractors: int = 3  # arestas de domínio espúrias (ontologia imperfeita)
    structures: tuple | None = None  # subconjunto de (C5, C1a, C1b, C2a, C2b, C3, C4); None = todas
    loop_frac: float = 0.0       # fração de blocos com retrabalho (volta ao bloco anterior)
    loop_p: float = 0.3          # prob. de o retrabalho ocorrer em um caso
    n_resources: int = 12
    seed: int = 0


@dataclass
class SyntheticProcess:
    log: pd.DataFrame
    activities: list[str]
    model_edges: list[tuple[str, str]]          # modelo normativo (explícito)
    domain_edges: list[tuple[str, str]]         # ontologia leve (parcial e ruidosa)
    labels: dict[tuple[str, str], int] = field(default_factory=dict)  # gabarito
    name: str = ""
    cfg: object = None
    cat_mask: object = None


def _place(rng, n, needs):
    """Escolhe posições de blocos para as estruturas plantadas respeitando distâncias."""
    for _ in range(5000):
        free = list(rng.permutation(n))
        out, ok = {}, True
        for key, gap in needs:
            a, b = sorted(free[:2])
            if b - a < gap:
                ok = False
                break
            out[key] = (a, b)
            free = free[2:]
        if ok:
            return out
    raise RuntimeError("não foi possível posicionar as estruturas plantadas")


def generate_process(cfg: GenConfig, name: str = "proc") -> SyntheticProcess:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_blocks
    # 1) estruturas plantadas: (chave, distância mínima entre blocos)
    needs = [("C5", 3), ("C1a", 2), ("C1b", 2), ("C2a", 2), ("C2b", 2), ("C3", 2), ("C4", 2)]
    if cfg.structures is not None:
        needs = [x for x in needs if x[0] in cfg.structures]
    pos = _place(rng, n, needs)
    btype = [None] * n
    for k, (a, b) in pos.items():
        if k == "C5":
            btype[a], btype[b] = "xor2", "xor2"
        elif k.startswith("C1"):
            btype[a], btype[b] = rng.choice(["opt", "xor2"]), "opt"
        elif k.startswith("C2"):
            btype[a], btype[b] = "opt", "opt"
        elif k == "C3":
            btype[a], btype[b] = "seq", "opt"
        elif k == "C4":
            btype[a], btype[b] = "seq", "seq"
    for i in range(n):
        if btype[i] is None:
            btype[i] = rng.choice(["seq", "opt", "xor2", "xor3", "and"], p=[.35, .2, .2, .1, .15])

    # 2) atividades por bloco
    blocks, acts = [], []
    for i, t in enumerate(btype):
        k = {"seq": 1, "opt": 1, "xor2": 2, "xor3": 3, "and": 2}[t]
        names = [f"A{len(acts) + m:02d}" for m in range(k)]
        acts += names
        blocks.append((t, names))
    first = lambda b: blocks[b][1][0]

    # 3) modelo normativo: arestas de fluxo entre blocos consecutivos
    model_edges = []
    for b in range(n - 1):
        src = blocks[b][1]
        dst = blocks[b + 1][1]
        for s in src:
            for d in dst:
                model_edges.append((s, d))
    loop_blocks = set()
    if cfg.loop_frac > 0:
        planted = {b for ab in pos.values() for b in ab}
        loop_blocks = {b for b in range(1, n) if b not in planted and rng.random() < cfg.loop_frac}
        for b in loop_blocks:                          # retrabalho: b volta para b-1 (aresta explícita)
            for s_ in blocks[b][1]:
                for d_ in blocks[b - 1][1]:
                    model_edges.append((s_, d_))
    # bloco opcional pode ser pulado: aresta b-1 -> b+1 também é explícita
    for b in range(1, n - 1):
        if blocks[b][0] == "opt":
            for s in blocks[b - 1][1]:
                for d in blocks[b + 1][1]:
                    model_edges.append((s, d))

    # 4) gabarito e parâmetros das dependências plantadas
    labels: dict[tuple[str, str], int] = {}
    a5, b5 = pos.get("C5", (-1, -1))
    if a5 >= 0:
        X, Y = blocks[a5][1], blocks[b5][1]
        for x in X:
            for y in Y:
                labels[(x, y)] = 4                      # C5 comportamental (escolha → escolha)
    seq_deps = []
    for k in ("C1a", "C1b"):
        if k not in pos:
            continue
        a, b = pos[k]
        pre = blocks[a][1][0] if blocks[a][0] == "opt" else rng.choice(blocks[a][1])
        dep = first(b)
        seq_deps.append((k, pre, dep))
        labels[(pre, dep)] = 0                          # C1 sequencial (dep exige pre antes)
    excl = []
    for k in ("C2a", "C2b"):
        if k not in pos:
            continue
        a, b = pos[k]
        excl.append((k, first(a), first(b)))
        labels[(first(a), first(b))] = 1                # C2 causal (exclusão de domínio)
    ctx_dur = ctx_occ = obj_creator = obj_inspector = None
    if "C3" in pos:
        a3, b3 = pos["C3"]
        ctx_dur, ctx_occ = first(a3), first(b3)
        labels[(ctx_dur, ctx_occ)] = 2                  # C3 contextual (fim de trimestre)
    if "C4" in pos:
        a4, b4 = pos["C4"]
        obj_creator, obj_inspector = first(a4), first(b4)
        labels[(obj_creator, obj_inspector)] = 3        # C4 estrutural (pedido 1:n entregas)

    # 5) ontologia leve: cobre parte dos pares causais + arestas espúrias
    domain_edges = [(e1, e2) for _, e1, e2 in excl if rng.random() < cfg.p_onto]
    added = 0
    while added < cfg.n_onto_distractors:
        i, j = sorted(rng.choice(len(acts), 2, replace=False))
        p = (acts[i], acts[j])
        if p not in labels and p not in domain_edges:
            domain_edges.append(p)
            added += 1

    # objetos distratores: tipo "DOC" tocado por 2 atividades sem compartilhar instâncias
    others = [a for a in acts if a not in (obj_creator, obj_inspector)]
    doc_users = list(rng.choice(others, 2, replace=False))

    base_dur = {a: float(rng.uniform(0.5, 8.0)) for a in acts}
    resources = {a: [f"R{int(r)}" for r in rng.choice(cfg.n_resources, rng.integers(1, 4), replace=False)] for a in acts}
    opt_p = {first(b): float(rng.uniform(0.4, 0.7)) for b in range(n) if blocks[b][0] == "opt"}

    # 6) simulação dos casos
    rows = []
    t0 = pd.Timestamp("2025-01-01")
    for c in range(cfg.n_cases):
        cid = f"{name}-c{c:04d}"
        start = t0 + pd.Timedelta(days=float(rng.uniform(0, 365)))
        quarter_end = int(start.month in (3, 6, 9, 12) and start.day >= 15)
        carga = float(rng.normal())                      # contexto distrator
        viol = {k: rng.random() < cfg.violation for k in ("C1a", "C1b", "C2a", "C2b", "C3", "C4", "C5")}
        trace = []                                       # lista de (atividade, objetos)
        done = set()
        x_idx = None
        n_obj = int(rng.integers(1, 4))
        b, looped = 0, set()
        while b < n:
            t, names = blocks[b]
            if t == "seq":
                chosen = [names[0]]
            elif t == "opt":
                a = names[0]
                p = opt_p[a]
                if a == ctx_occ:
                    p = 0.85 if quarter_end else 0.1
                    if viol["C3"]:
                        p = 0.5
                chosen = [a] if rng.random() < p else []
            elif t.startswith("xor"):
                if b == b5 and x_idx is not None and not viol["C5"]:
                    chosen = [names[x_idx]]
                else:
                    chosen = [names[int(rng.integers(len(names)))]]
                if b == a5:
                    x_idx = names.index(chosen[0])
            else:  # and
                chosen = list(rng.permutation(names))
            for a in chosen:
                # C1: dep só ocorre se pre ocorreu antes
                skip = False
                for k, pre, dep in seq_deps:
                    if a == dep and pre not in done and not viol[k]:
                        skip = True
                # C2: exclusão mútua
                for k, e1, e2 in excl:
                    if a == e2 and e1 in done and not viol[k]:
                        skip = True
                if skip:
                    continue
                if a == obj_creator:
                    objs = [f"ENT-{cid}-{m}" for m in range(n_obj)]
                    trace.append((a, ";".join(objs)))
                elif a == obj_inspector:
                    reps = n_obj if not viol["C4"] else int(rng.integers(1, 4))
                    for m in range(reps):
                        trace.append((a, f"ENT-{cid}-{m}"))
                elif a in doc_users:
                    trace.append((a, f"DOC-{cid}-{a}"))
                else:
                    trace.append((a, ""))
                done.add(a)
            if b in loop_blocks and b not in looped and rng.random() < cfg.loop_p:
                looped.add(b)
                b -= 1
            else:
                b += 1
        # ruído de evento
        noisy = []
        for ev in trace:
            r = rng.random()
            if r < cfg.event_noise:
                continue
            noisy.append(ev)
            if r > 1 - cfg.event_noise:
                noisy.append((acts[int(rng.integers(len(acts)))], ""))
        ts = start
        for a, objs in noisy:
            d = base_dur[a] * float(rng.lognormal(0, 0.3))
            if a == ctx_dur and quarter_end and not viol["C3"]:
                d *= 3.0
            ts = ts + pd.Timedelta(hours=d)
            rows.append(dict(case_id=cid, activity=a, timestamp=ts,
                             resource=str(rng.choice(resources[a])), objects=objs,
                             ctx_fim_trimestre=quarter_end, ctx_carga=carga))
    log = pd.DataFrame(rows)
    return SyntheticProcess(log=log, activities=acts, model_edges=sorted(set(model_edges)),
                            domain_edges=domain_edges, labels=labels, name=name)


def generate_corpus(n_processes: int, base_seed: int = 0, **kw) -> list[SyntheticProcess]:
    return [generate_process(GenConfig(seed=base_seed + k, **kw), name=f"P{k:02d}")
            for k in range(n_processes)]


def generate_corpus_v3(n_processes: int, base_seed: int = 0) -> list[SyntheticProcess]:
    """Benchmark da iteração 3: tamanho de processo variável, subconjunto de estruturas plantadas,
    retrabalho (laços), taxas de violação e de ruído sorteadas por processo e disponibilidade de dados
    aleatória: parte dos processos não tem identificadores de objeto e/ou variáveis de contexto (como a
    maioria dos logs reais); nesses, a categoria correspondente não é plantada e fica mascarada."""
    out = []
    for k in range(n_processes):
        r = np.random.default_rng(base_seed + k + 10_000)
        nb = int(r.integers(6, 25))
        has_obj, has_ctx = bool(r.random() < 0.6), bool(r.random() < 0.6)
        pool = ["C5", "C1a", "C1b", "C2a", "C2b"] + (["C3"] if has_ctx else []) + (["C4"] if has_obj else [])
        m = min(len(pool), max(2, nb // 3))
        done = False
        while not done:
            st = tuple(r.choice(pool, m, replace=False))
            c = GenConfig(n_blocks=nb, n_cases=int(r.choice([300, 800, 2000])),
                          violation=float(r.choice([0.0, 0.02, 0.05, 0.10, 0.20, 0.30])),
                          event_noise=float(r.choice([0.0, 0.01, 0.02, 0.05])),
                          structures=st, loop_frac=0.15, n_resources=int(r.choice([5, 12, 40, 120])),
                          seed=base_seed + k)
            try:
                p = generate_process(c, name=f"V{base_seed + k}")
                done = True
            except RuntimeError:
                m -= 1
        if not has_obj:
            p.log["objects"] = ""
        if not has_ctx:
            p.log = p.log.drop(columns=[x for x in p.log.columns if x.startswith("ctx_")])
        p.cfg = c
        p.cat_mask = [1, 1, int(has_ctx), int(has_obj), 1]
        out.append(p)
    return out
