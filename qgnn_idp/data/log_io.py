"""Parser de dados processuais (Seção 7.2.1).

Normaliza logs CSV/XES para a representação tabular interna:
  case_id | activity | timestamp | resource | objects | ctx_* (atributos de contexto do caso)
"""
from __future__ import annotations

import pandas as pd

INTERNAL = ["case_id", "activity", "timestamp"]


def normalize(df: pd.DataFrame, case_col="case_id", act_col="activity", ts_col="timestamp",
              resource_col: str | None = "resource", objects_col: str | None = "objects",
              context_cols: list[str] | None = None) -> pd.DataFrame:
    out = pd.DataFrame({
        "case_id": df[case_col].astype(str),
        "activity": df[act_col].astype(str),
        "timestamp": pd.to_datetime(df[ts_col], utc=True, errors="coerce").dt.tz_localize(None),
    })
    out["resource"] = df[resource_col].astype(str) if resource_col and resource_col in df else ""
    out["objects"] = df[objects_col].fillna("").astype(str) if objects_col and objects_col in df else ""
    for c in context_cols or [c for c in df.columns if c.startswith("ctx_")]:
        name = c if c.startswith("ctx_") else f"ctx_{c}"
        out[name] = pd.to_numeric(df[c], errors="coerce")
    out = out.dropna(subset=["timestamp"])   # eventos repetidos são mantidos: são dados do log
    return out.sort_values(["case_id", "timestamp"], kind="stable").reset_index(drop=True)


def read_csv(path: str, **kw) -> pd.DataFrame:
    return normalize(pd.read_csv(path), **kw)


def read_xes(path: str, context_cols: list[str] | None = None) -> pd.DataFrame:
    """Lê XES via PM4Py (opcional: pip install pm4py)."""
    import pm4py  # noqa: import tardio, dependência opcional
    df = pm4py.convert_to_dataframe(pm4py.read_xes(path))
    return normalize(df, case_col="case:concept:name", act_col="concept:name",
                     ts_col="time:timestamp", resource_col="org:resource", objects_col=None,
                     context_cols=context_cols or [])
