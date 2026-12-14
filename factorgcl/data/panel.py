"""In-memory (date x stock) panel produced by `prepare_panel`."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MARKET_IDS = {"KOSPI": 1, "KOSDAQ": 2}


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
