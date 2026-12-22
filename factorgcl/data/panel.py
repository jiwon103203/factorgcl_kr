"""In-memory (date x stock) panel produced by `prepare_panel`."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MARKET_IDS = {"KOSPI": 1, "KOSDAQ": 2}
EOK = 1e8  # 1억원: market-cap limits in the config are in 억원, the mktcap column is in 원


@dataclass
class Panel:
    dates: np.ndarray            # (T,) datetime64[D]
    codes: np.ndarray            # (N,) str
    open: np.ndarray             # (T, N) float32, adjusted
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    vwap: np.ndarray
    volume: np.ndarray
    value: np.ndarray
    listed: np.ndarray           # (T, N) bool: between first and last date of the security
    traded: np.ndarray           # (T, N) bool: listed and volume > 0
    market: np.ndarray           # (T, N) int8: 0 other, 1 KOSPI, 2 KOSDAQ
    industry: np.ndarray         # (T, N) int16: -1 unknown
    industry_names: list[str]
    mktcap: np.ndarray | None = None
    names: np.ndarray | None = None
    universes: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.close.shape

    @property
    def n_industries(self) -> int:
        return len(self.industry_names)

    def date_index(self, date) -> int:
        """Index of the first trading date >= `date`."""
        return int(np.searchsorted(self.dates, np.datetime64(pd.Timestamp(date).date(), "D")))

    def index_dates(self, idx) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.dates[np.asarray(idx)])

    @classmethod
    def load(cls, directory: str | Path) -> "Panel":
        directory = Path(directory)
        z = np.load(directory / "panel.npz", allow_pickle=False)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        universes = {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith("universe__")}
        return cls(
            dates=z["dates"], codes=z["codes"],
            open=z["open"], high=z["high"], low=z["low"], close=z["close"], vwap=z["vwap"],
            volume=z["volume"], value=z["value"], listed=z["listed"], traded=z["traded"],
            market=z["market"], industry=z["industry"], industry_names=meta["industry_names"],
            mktcap=z["mktcap"] if "mktcap" in z.files else None,
            names=z["names"] if "names" in z.files else None,
            universes=universes,
        )


def size_panel(panel: Panel, metric: str, window: int) -> np.ndarray:
    """(T, N) mean of the size metric over the trailing `window` days up to and including t (NaN if unlisted)."""
    if metric == "auto":
        metric = "mktcap" if panel.mktcap is not None else "value"
    if metric == "mktcap":
        if panel.mktcap is None:
            raise ValueError("size_metric=mktcap but the panel has no mktcap column")
        raw = np.where(panel.listed, panel.mktcap, np.nan)
    elif metric == "value":
        raw = np.where(panel.listed, panel.value, np.nan)
    else:
        raise ValueError(metric)
    return pd.DataFrame(raw).rolling(window, min_periods=1).mean().to_numpy()


def mktcap_band(panel: Panel, min_eok: float = 0, max_eok: float = 0, window: int = 20) -> np.ndarray | None:
    """(T, N) bool: listed and the trailing `window`-day mean market cap lies in [min_eok, max_eok] 억원.

    A bound of 0 is no bound; returns None when neither is set.  Uses data up to the close of t only.
    A stock without a market cap fails an active bound."""
    lo, hi = float(min_eok or 0), float(max_eok or 0)
    if lo < 0 or hi < 0 or (hi and lo > hi):
        raise ValueError(f"invalid market-cap limits min={min_eok} max={max_eok} (억원; 0 = no bound)")
    if not lo and not hi:
        return None
    if panel.mktcap is None:
        raise ValueError("a market-cap limit needs the mktcap (시가총액) column in the prices file")
    cap = size_panel(panel, "mktcap", window)
    seen = cap[panel.listed]
    seen = seen[np.isfinite(seen)]
    if not seen.size:
        raise ValueError("the mktcap column is empty: cannot apply a market-cap limit")
    med = float(np.median(seen))
    if med < 1e9:  # a listed Korean stock is worth well over 10억원; 백만원 / 천원 units land far below
        raise ValueError(f"median market cap is {med:,.0f}: the mktcap column does not look like 원. "
                         "Convert it to 원 before prepare_data.py (limits are given in 억원).")
    ok = panel.listed & np.isfinite(cap)
    if lo:
        ok &= cap >= lo * EOK
    if hi:
        ok &= cap <= hi * EOK
    return ok


def top_n_mask(size: np.ndarray, pool: np.ndarray, n: int) -> np.ndarray:
    """(T, N) bool: on each day, the `n` stocks of `pool` with the largest `size` (NaN is never picked)."""
    s = np.where(pool, size, np.nan)
    order = np.argsort(-np.nan_to_num(s, nan=-np.inf), axis=1, kind="stable")    # descending, NaN last
    ranks = np.empty_like(order)
    ranks[np.arange(s.shape[0])[:, None], order] = np.arange(s.shape[1])[None, :]
    return (ranks < n) & np.isfinite(s)


def mktcap_top_n(panel: Panel, n: int, window: int = 20, band: np.ndarray | None = None) -> np.ndarray | None:
    """(T, N) bool: the `n` largest KOSPI + KOSDAQ stocks (combined) by trailing `window`-day mean market cap.

    Ranked among the stocks listed on day t (inside `band` when given), as the backtest universe
    {market: ALL, size: n} does, so a stock keeps its rank on a halted day.  n = 0 is no limit (None).
    Uses data up to the close of t only."""
    n = int(n or 0)
    if n < 0:
        raise ValueError(f"invalid market-cap rank limit top_n_mktcap={n} (0 = none)")
    if not n:
        return None
    if panel.mktcap is None:
        raise ValueError("a market-cap rank limit (top_n_mktcap) needs the mktcap (시가총액) column")
    pool = panel.listed & ((panel.market == 1) | (panel.market == 2))
    if band is not None:
        pool = pool & band
    return top_n_mask(size_panel(panel, "mktcap", window), pool, n)
