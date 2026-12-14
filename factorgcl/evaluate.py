"""Information coefficient metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def pearson_cols(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-column Pearson correlation ignoring NaN labels -> (L,) with NaN where undefined."""
    out = torch.full((y.shape[1],), float("nan"), device=y.device)
    for j in range(y.shape[1]):
        m = torch.isfinite(y[:, j])
        if int(m.sum()) < 3:
            continue
        p, t = pred[m, j], y[m, j]
        p, t = p - p.mean(), t - t.mean()
        den = p.norm() * t.norm()
        if den > 0:
            out[j] = (p * t).sum() / den
    return out


def daily_ic(df: pd.DataFrame, horizons: list[int], rank: bool = False) -> pd.DataFrame:
    """df has columns date, pred_{h}, label_{h}.  Returns a (date x horizon) IC table."""
    res = {}
    for h in horizons:
        sub = df[["date", f"pred_{h}", f"label_{h}"]].dropna()
        if rank:
            sub = sub.assign(**{
                f"pred_{h}": sub.groupby("date")[f"pred_{h}"].rank(),
                f"label_{h}": sub.groupby("date")[f"label_{h}"].rank(),
            })
        g = sub.groupby("date")
        res[h] = g[[f"pred_{h}", f"label_{h}"]].corr().xs(f"pred_{h}", level=1)[f"label_{h}"]
    return pd.DataFrame(res)


def summarize_ic(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    ic = daily_ic(df, horizons)
    ric = daily_ic(df, horizons, rank=True)
    rows = []
    for h in horizons:
        a, r = ic[h].dropna(), ric[h].dropna()
        rows.append({
            "horizon": h,
            "IC": a.mean(), "ICIR": a.mean() / a.std() if a.std() > 0 else np.nan,
            "RankIC": r.mean(), "RankICIR": r.mean() / r.std() if r.std() > 0 else np.nan,
            "IC>0 share": (a > 0).mean(), "days": len(a),
        })
    return pd.DataFrame(rows).set_index("horizon")
