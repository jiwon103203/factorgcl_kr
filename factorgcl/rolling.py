"""Rolling train / valid / test windows with purging.

A training sample at day t looks forward up to t + 1 + max(Δt) (labels) and t + T' (future window of the
contrastive loss).  Samples whose look-ahead reaches into the next segment are dropped (purged), so the
validation year never sees test-period prices and training never sees validation-period prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DataConfig, RollingConfig


@dataclass
class Window:
    name: str
    train_days: np.ndarray
    valid_days: np.ndarray
    test_days: np.ndarray

    def describe(self, dates: np.ndarray) -> str:
        def rng(d):
            return f"{pd.Timestamp(dates[d[0]]).date()}~{pd.Timestamp(dates[d[-1]]).date()} ({len(d)}d)" if len(d) else "empty"
        return f"[{self.name}] train {rng(self.train_days)} | valid {rng(self.valid_days)} | test {rng(self.test_days)}"


def lookahead_gap(dcfg: DataConfig) -> int:
    """Trading days a sample at t needs after t: max(1 + max horizon, T')."""
    return max(1 + max(dcfg.horizons), dcfg.future_len)


def _segment(dates: np.ndarray, lo: pd.Timestamp, hi: pd.Timestamp) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return np.nonzero((d >= lo) & (d < hi))[0]


def make_windows(dates: np.ndarray, rcfg: RollingConfig, dcfg: DataConfig) -> list[Window]:
    gap = lookahead_gap(dcfg)
    last = pd.Timestamp(dates[-1])
    test_end = min(pd.Timestamp(rcfg.test_end), last) + pd.Timedelta(days=1)
    start = pd.Timestamp(rcfg.test_start)
    windows = []
    while start < test_end:
        valid_start = start - pd.DateOffset(months=rcfg.valid_months)
        train_start = valid_start - pd.DateOffset(months=rcfg.train_months)
        stop = min(start + pd.DateOffset(months=rcfg.test_months), test_end)
        train = _segment(dates, train_start, valid_start)
        valid = _segment(dates, valid_start, start)
        test = _segment(dates, start, stop)
        if len(valid):
            train = train[train + gap < valid[0]]
        if len(test):
            valid = valid[valid + gap < test[0]]
        name = f"{start.date()}"
        if len(test) and len(train) and len(valid):
            windows.append(Window(name, train, valid, test))
        start = stop
    if not windows:
        raise ValueError("No rolling window fits the data range; check rolling.test_start / data dates")
    return windows
