"""Camada de representação processual (Seções 6.4 e 7.2.2).

Constrói G = (V, E, T_v, T_e, X, Y) como torch_geometric.data.HeteroData:

  nós:    activity | resource | object (tipo de objeto) | context (variável de contexto)
  arestas (com atributos, dimensão comum EDGE_DIM):
    activity -df->      activity    directly-follows (frequência, intervalo médio)
    activity -ef->      activity    eventually-follows (frequência)
    activity -modelo->  activity    fluxo do modelo normativo (BPMN)
    activity -dominio-> activity    ontologia leve / regulação (Seção 8.3)
    resource -executa-> activity
    activity -manipula-> object     (frações, objetos por evento, criação)
    activity -compartilha_objeto-> activity  (OCEL: instâncias compartilhadas, cardinalidade)
    context -afeta->    activity    (correlação com ocorrência e duração)
  + arestas reversas (rev_*) para que mensagens fluam nos dois sentidos.

Também calcula, para cada par candidato (i, j) sem aresta no modelo normativo, o vetor de
evidências por par (estatísticas do log), usado no decodificador e no catálogo (RF6).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

EDGE_DIM = 4
N_CAT = 5
PAIR_FEATURES = ["df_ij", "df_ji", "ef_ij", "ef_ji", "R_j_req_i", "R_i_req_j", "LD_ij",
                 "P_j_dado_i", "P_i_dado_j", "exclusividade", "log_lift", "delta_influencia",
                 "cobertura_i", "cobertura_j", "aresta_ontologia"]


@dataclass
class GraphSample:
    name: str
    activities: list[str]
    hetero: HeteroData
    cand: torch.Tensor            # (2, M) índices de atividade (fonte, alvo)
    pair_x: torch.Tensor          # (M, len(PAIR_FEATURES)) evidências do log por par
    het_pair_x: torch.Tensor      # (M, k) evidências heterogêneas achatadas (baseline Raso+)
    y_exist: torch.Tensor         # (M,) 0/1
    y_cat: torch.Tensor           # (M,) categoria 0..4 ou -1
    cat_mask: torch.Tensor        # (5,) bool: prontidão evidencial (Seção 6.6.2)
    support: np.ndarray = field(default=None)  # (M,) casos de suporte (i e j no caso)
    node_names: dict = field(default_factory=dict)  # tipo -> nomes (interpretabilidade)


def _semantic_hash(name: str, dim: int = 8) -> np.ndarray:
    """Embedding semântico barato (hash de trigramas). Substituível por sentence-transformers."""
    v = np.zeros(dim)
    s = f"##{name.lower()}##"
    for k in range(len(s) - 2):
        h = int(hashlib.md5(s[k:k + 3].encode()).hexdigest(), 16)
        v[h % dim] += 1 if (h >> 8) % 2 else -1
    return v / (np.linalg.norm(v) + 1e-9)


def _pad(a: np.ndarray) -> np.ndarray:
    a = np.atleast_2d(a).astype(np.float32)
    out = np.zeros((a.shape[0], EDGE_DIM), np.float32)
    out[:, :a.shape[1]] = a
    return out


def build_graph(log: pd.DataFrame, model_edges=(), domain_edges=(), labels=None,
                name="proc", min_freq: float = 0.01, cat_mask=None,
                activities: list[str] | None = None) -> GraphSample:
    labels = labels or {}
    log = log.sort_values(["case_id", "timestamp"], kind="stable").reset_index(drop=True)
    acts = activities or sorted(log["activity"].unique())
    aidx = {a: k for k, a in enumerate(acts)}
    N = len(acts)
    log = log[log["activity"].isin(aidx)].copy()
    log["a"] = log["activity"].map(aidx)
    # duração do evento = tempo desde o evento anterior no caso
    dt = log.groupby("case_id")["timestamp"].diff().dt.total_seconds() / 3600.0
    log["dur"] = dt.fillna(dt.median() if dt.notna().any() else 1.0).clip(lower=1e-3)

    cases = list(log.groupby("case_id", sort=False))
    C = len(cases)
    pres = np.zeros((C, N), bool)
    first = np.full((C, N), np.inf)
    last = np.full((C, N), -np.inf)
    df_case = np.zeros((N, N))
    df_ev = np.zeros((N, N))
    gap_sum = np.zeros((N, N))
    occ = np.zeros(N)
    relpos = [[] for _ in range(N)]
    start_ct = np.zeros(N)
    end_ct = np.zeros(N)
    ctx_cols = [c for c in log.columns if c.startswith("ctx_")]
    ctx_vals = np.zeros((C, len(ctx_cols)))
    for c, (_, g) in enumerate(cases):
        seq = g["a"].to_numpy()
        ts = g["timestamp"].to_numpy()
        L = len(seq)
        pres[c, seq] = True
        for p, a in enumerate(seq):
            first[c, a] = min(first[c, a], p)
            last[c, a] = max(last[c, a], p)
            occ[a] += 1
            relpos[a].append(p / max(L - 1, 1))
        start_ct[seq[0]] += 1
        end_ct[seq[-1]] += 1
        seen = set()
        for p in range(L - 1):
            i, j = seq[p], seq[p + 1]
            df_ev[i, j] += 1
            gap_sum[i, j] += (ts[p + 1] - ts[p]) / np.timedelta64(1, "h")
            seen.add((i, j))
        for i, j in seen:
            df_case[i, j] += 1
        if ctx_cols:
            ctx_vals[c] = g[ctx_cols].iloc[0].to_numpy(dtype=float)

    cov = pres.mean(0)
    cnt = pres.sum(0).astype(float)
    # eventually-follows por caso: alguma ocorrência de i antes de alguma de j
    ef_case = np.zeros((N, N))
    prec_first = np.zeros((N, N))   # i ocorre antes da primeira ocorrência de j
    for c in range(C):
        P = np.where(pres[c])[0]
        fi = first[c, P]
        la = last[c, P]
        ef_case[np.ix_(P, P)] += (fi[:, None] < la[None, :])
        prec_first[np.ix_(P, P)] += (fi[:, None] < fi[None, :])
    np.fill_diagonal(ef_case, 0)
    np.fill_diagonal(prec_first, 0)
    co = pres.T.astype(float) @ pres.astype(float)       # casos com i e j

    # --- evidências por par (Seção 3.5.3: R, LD; co-ocorrência; influência) ---
    eps = 1e-9
    R = prec_first / (cnt[None, :] + eps)                 # R[i,j]: em casos com j, i veio antes
    efonly = np.clip(ef_case - df_case, 0, None)
    LD = np.where(ef_case > 0, efonly / (df_case + efonly + eps), 0.0)
    Pj_i = co / (cnt[:, None] + eps)                      # P(j | i)
    Pj_noti = (cnt[None, :] - co) / (C - cnt[:, None] + eps)
    excl = 1 - co / (np.minimum(cnt[:, None], cnt[None, :]) + eps)
    lift = np.log((co / C + 1e-3) / (cov[:, None] * cov[None, :] + 1e-3))
    delta = Pj_i - Pj_noti
    onto = np.zeros((N, N))
    for s, d in domain_edges:
        if s in aidx and d in aidx:
            onto[aidx[s], aidx[d]] = onto[aidx[d], aidx[s]] = 1

    # --- atributos dos nós de atividade (Seção 6.4.2) ---
    dur_mean = np.array([log.loc[log.a == a, "dur"].apply(np.log).mean() if occ[a] else 0 for a in range(N)])
    dur_std = np.array([log.loc[log.a == a, "dur"].apply(np.log).std() if occ[a] > 1 else 0 for a in range(N)])
    dur_mean = dur_mean - np.median(dur_mean)
    model_set = {(aidx[s], aidx[d]) for s, d in model_edges if s in aidx and d in aidx}
    m_in = np.zeros(N); m_out = np.zeros(N)
    for s, d in model_set:
        m_out[s] += 1; m_in[d] += 1
    dfa = df_case / C
    xa = np.column_stack([
        cov, occ / np.maximum(cnt, 1), [np.mean(r) if r else 0 for r in relpos],
        [np.std(r) if r else 0 for r in relpos], start_ct / C, end_ct / C,
        dur_mean, np.nan_to_num(dur_std), (dfa > min_freq).sum(0) / N, (dfa > min_freq).sum(1) / N,
        m_in / N, m_out / N, np.stack([_semantic_hash(a) for a in acts]),
    ]).astype(np.float32)

    H = HeteroData()
    H["activity"].x = torch.tensor(xa)

    def add_edges(src_t, rel, dst_t, pairs, attr):
        if len(pairs) == 0:
            return
        ei = torch.tensor(np.array(pairs).T, dtype=torch.long)
        ea = torch.tensor(_pad(np.array(attr)))
        H[src_t, rel, dst_t].edge_index = ei
        H[src_t, rel, dst_t].edge_attr = ea
        H[dst_t, f"rev_{rel}", src_t].edge_index = ei.flip(0)
        H[dst_t, f"rev_{rel}", src_t].edge_attr = ea

    gmed = np.median(gap_sum[df_ev > 0] / df_ev[df_ev > 0]) if (df_ev > 0).any() else 1.0
    p = [(i, j) for i in range(N) for j in range(N) if dfa[i, j] > min_freq]
    add_edges("activity", "df", "activity", p,
              [[dfa[i, j], np.log((gap_sum[i, j] / df_ev[i, j] + 1e-3) / (gmed + 1e-3))] for i, j in p])
    efa = ef_case / C
    p = [(i, j) for i in range(N) for j in range(N) if efa[i, j] > min_freq and i != j]
    add_edges("activity", "ef", "activity", p, [[efa[i, j], LD[i, j]] for i, j in p])
    p = sorted(model_set)
    add_edges("activity", "modelo", "activity", p, [[1.0]] * len(p))
    p = [(aidx[s], aidx[d]) for s, d in domain_edges if s in aidx and d in aidx]
    add_edges("activity", "dominio", "activity", p, [[1.0]] * len(p))

    # recursos
    names = {"activity": list(acts), "context": [c[4:] for c in ctx_cols]}
    res = [r for r in log["resource"].unique() if r and r != "nan"]
    names["resource"] = list(res)
    if res:
        ridx = {r: k for k, r in enumerate(res)}
        ra = log.groupby(["resource", "a"]).size()
        H["resource"].x = torch.tensor(np.column_stack([
            [log.loc[log.resource == r, "a"].nunique() / N for r in res],
            [(log.resource == r).mean() for r in res]]).astype(np.float32))
        p, at = [], []
        for (r, a), v in ra.items():
            if r in ridx:
                p.append((ridx[r], a)); at.append([v / occ[a]])
        add_edges("resource", "executa", "activity", p, at)

    # objetos de dados (estilo OCEL)
    share = np.zeros((N, N)); card = np.zeros((N, N))
    ev = log[log["objects"].astype(str).str.len() > 0][["a", "objects", "timestamp"]]
    if len(ev):
        ev = ev.assign(obj=ev["objects"].astype(str).str.split(";")).explode("obj")
        ev["otype"] = ev["obj"].str.split("-").str[0]
        otypes = sorted(ev["otype"].unique())
        oidx = {o: k for k, o in enumerate(otypes)}
        names["object"] = list(otypes)
        firsttouch = ev.sort_values("timestamp").groupby("obj")["a"].first()
        ev["creator"] = ev["obj"].map(firsttouch)
        H["object"].x = torch.tensor(np.column_stack([
            [(ev.otype == o).sum() / len(ev) for o in otypes],
            [ev[ev.otype == o].groupby(["a", "timestamp"]).size().mean() for o in otypes],
            [ev[ev.otype == o]["obj"].nunique() / C for o in otypes]]).astype(np.float32))
        p, at = [], []
        for (a, o), g in ev.groupby(["a", "otype"]):
            p.append((a, oidx[o]))
            at.append([len(g.groupby("timestamp")) / occ[a], g.groupby("timestamp").size().mean() / 3,
                       (g["creator"] == a).mean()])
        add_edges("activity", "manipula", "object", p, at)
        created = ev.groupby("creator")["obj"].nunique()
        for j, g in ev.groupby("a"):
            inst = g.drop_duplicates("obj")
            for i, k in inst["creator"].value_counts().items():
                if i != j:
                    share[i, j] = k / len(inst)
                    card[i, j] = (g["creator"] == i).sum() / max(created.get(i, 1), 1)
        p = [(i, j) for i in range(N) for j in range(N) if share[i, j] >= 0.05]
        add_edges("activity", "compartilha_objeto", "activity", p,
                  [[share[i, j], card[i, j]] for i, j in p])

    # variáveis de contexto
    ctx_aff = np.zeros((len(ctx_cols), N))
    if ctx_cols:
        H["context"].x = torch.tensor(np.column_stack([
            ctx_vals.mean(0), ctx_vals.std(0),
            [float(np.isin(np.unique(ctx_vals[:, k]), [0, 1]).all()) for k in range(len(ctx_cols))]
        ]).astype(np.float32))
        case_dur = np.full((C, N), np.nan)
        for c, (_, g) in enumerate(cases):
            m = g.groupby("a")["dur"].mean()
            case_dur[c, m.index.to_numpy()] = np.log(m.to_numpy())
        p, at = [], []
        for k in range(len(ctx_cols)):
            v = ctx_vals[:, k]
            hi = v > np.median(v) if not np.isin(np.unique(v), [0, 1]).all() else v == 1
            for a in range(N):
                o = pres[:, a].astype(float)
                corr = np.corrcoef(v, o)[0, 1] if o.std() > 0 and v.std() > 0 else 0.0
                d_hi = np.nanmean(case_dur[hi, a]) if np.isfinite(case_dur[hi, a]).any() else 0
                d_lo = np.nanmean(case_dur[~hi, a]) if np.isfinite(case_dur[~hi, a]).any() else 0
                dr = float(np.nan_to_num(d_hi - d_lo))
                ctx_aff[k, a] = max(abs(corr), min(abs(dr), 1.0))
                p.append((k, a)); at.append([corr, abs(corr), dr, abs(dr)])
        add_edges("context", "afeta", "activity", p, at)

    # --- pares candidatos: todos os pares ordenados sem aresta explícita no modelo ---
    cand = [(i, j) for i in range(N) for j in range(N) if i != j and (i, j) not in model_set]
    ci = np.array([c[0] for c in cand]); cj = np.array([c[1] for c in cand])
    pair = np.column_stack([
        dfa[ci, cj], dfa[cj, ci], efa[ci, cj], efa[cj, ci], R[ci, cj], R[cj, ci], LD[ci, cj],
        Pj_i[ci, cj], Pj_i[cj, ci], excl[ci, cj], lift[ci, cj], delta[ci, cj], cov[ci], cov[cj],
        onto[ci, cj]]).astype(np.float32)
    ctx_prod = (ctx_aff[:, ci] * ctx_aff[:, cj]).max(0) if ctx_cols else np.zeros(len(cand))
    het = np.column_stack([share[ci, cj], card[ci, cj], ctx_prod, xa[ci, :12], xa[cj, :12]]).astype(np.float32)
    act_names = {k: a for a, k in aidx.items()}
    y_e = np.array([1 if (act_names[i], act_names[j]) in labels else 0 for i, j in cand])
    y_c = np.array([labels.get((act_names[i], act_names[j]), -1) for i, j in cand])
    mask = torch.ones(N_CAT, dtype=torch.bool) if cat_mask is None else torch.as_tensor(cat_mask, dtype=torch.bool)
    return GraphSample(
        name=name, activities=acts, hetero=H,
        cand=torch.tensor(np.stack([ci, cj]), dtype=torch.long),
        pair_x=torch.tensor(pair), het_pair_x=torch.tensor(het),
        y_exist=torch.tensor(y_e, dtype=torch.float32), y_cat=torch.tensor(y_c, dtype=torch.long),
        cat_mask=mask, support=co[ci, cj].astype(int), node_names=names)
