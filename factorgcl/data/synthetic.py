"""Synthetic KOSPI/KOSDAQ-like data with a planted factor structure, for smoke tests only.

Daily log return of stock i:
    r = b_mkt * mkt + g[industry] + Σ_m b_m * f_m + u
  * industry factors g and hidden factors f follow AR(1) processes (phi > 0), so a model that infers the
    (unobserved) hidden-factor exposures b_m from co-movement can forecast part of the next returns;
  * u has a short-term reversal term (also forecastable from the stock's own history).
Also generates the messy parts of real data: late listings, delistings, trading halts, a reclassified
industry, KOSDAQ -> KOSPI transfers, preferred shares and SPACs that must be filtered out, and locked
limit-up days.  None of this resembles any real security.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic(out_dir: str | Path, n_stocks: int = 400, start: str = "2016-01-01", end: str = "2019-12-31",
                   n_industries: int = 12, n_hidden: int = 4, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks

    def ar1(phi, sigma, shape):
        x = np.zeros(shape)
        e = rng.normal(0, sigma, shape)
        for t in range(1, shape[0]):
            x[t] = phi * x[t - 1] + e[t]
        return x

    mkt = rng.normal(0.0003, 0.010, T)
    g = ar1(0.10, 0.006, (T, n_industries))
    f = ar1(0.25, 0.008, (T, n_hidden))
    ind = rng.integers(0, n_industries, N)
    b_mkt = rng.uniform(0.6, 1.4, N)
    b_hid = rng.normal(0, 1, (N, n_hidden)) * (rng.random((N, n_hidden)) < 0.5)  # sparse hidden exposures
    sig = rng.uniform(0.012, 0.03, N)
    u = np.zeros((T, N))
    eps = rng.normal(0, 1, (T, N)) * sig
    for t in range(1, T):
        u[t] = -0.08 * u[max(t - 5, 0):t].sum(axis=0) + eps[t]
    r = b_mkt * mkt[:, None] + g[:, ind] + f @ b_hid.T + u
    r = np.clip(r, -0.26, 0.26)

    # lifecycle: 6% list late, 6% delist early
    first = np.zeros(N, dtype=int)
    last = np.full(N, T - 1)
    late = rng.random(N) < 0.06
    first[late] = rng.integers(T // 5, T // 2, late.sum())
    gone = (rng.random(N) < 0.06) & ~late
    last[gone] = rng.integers(T // 2, T - 30, gone.sum())

    logp = np.log(rng.uniform(2000, 150000, N)) + np.cumsum(r, axis=0)
    close = np.exp(logp)
    open_ = close * np.exp(-r * rng.uniform(0.2, 0.8, (T, N)))
    span = np.abs(rng.normal(0, 0.008, (T, N))) + 0.002
    high = np.maximum(open_, close) * np.exp(span)
    low = np.minimum(open_, close) * np.exp(-span)
    w = rng.dirichlet([1, 1, 1, 1], (T, N))
    vwap = w[..., 0] * open_ + w[..., 1] * high + w[..., 2] * low + w[..., 3] * close
    base_vol = np.exp(rng.normal(11, 1.2, N))
    volume = np.round(base_vol * np.exp(rng.normal(0, 0.5, (T, N)) + 8 * np.abs(r))).astype(np.int64)

    # halts: a few 3-10 day spells with zero volume and a flat bar
    for i in rng.choice(N, N // 15, replace=False):
        s = rng.integers(first[i] + 70, max(first[i] + 71, last[i] - 15))
        k = rng.integers(3, 11)
        volume[s:s + k, i] = 0
        close[s:s + k, i] = close[s - 1, i]
        open_[s:s + k, i] = high[s:s + k, i] = low[s:s + k, i] = vwap[s:s + k, i] = close[s - 1, i]
    # locked limit-up days
    for i in rng.choice(N, N // 20, replace=False):
        s = rng.integers(first[i] + 70, max(first[i] + 71, last[i] - 2))
        if volume[s, i] > 0:
            px = close[s - 1, i] * 1.3
            jump = px / close[s, i]
            for arr in (open_, high, low, close, vwap):      # the jump persists afterwards
                arr[s + 1:, i] *= jump
            open_[s, i] = high[s, i] = low[s, i] = close[s, i] = vwap[s, i] = px

    shares = rng.uniform(5e6, 3e8, N)
    market = np.where(rng.random(N) < 0.4, "KOSPI", "KOSDAQ").astype(object)
    codes = [f"{100000 + 10 * k:06d}" for k in range(N)]
    names = [f"합성종목{k:03d}" for k in range(N)]

    rows = []
    for i in range(N):
        sl = slice(first[i], last[i] + 1)
        m = np.full(last[i] - first[i] + 1, market[i], dtype=object)
        if i % 97 == 5:                                   # transfer KOSDAQ -> KOSPI half way
            m[:] = "KOSDAQ"
            m[len(m) // 2:] = "KOSPI"
        d = pd.DataFrame({
            "date": dates[sl], "code": codes[i], "name": names[i], "market": m,
            "open": open_[sl, i].round(0), "high": high[sl, i].round(0), "low": low[sl, i].round(0),
            "close": close[sl, i].round(0), "volume": volume[sl, i],
        })
        d["value"] = (vwap[sl, i] * volume[sl, i]).round(0)
        d["mktcap"] = d["close"] * shares[i]
        rows.append(d)
    # securities that must be filtered: preferred shares and SPACs
    for k, (code, name) in enumerate([("100005", "합성종목000우"), ("100017", "합성종목001우B"), ("900010", "합성스팩1호")]):
        d = rows[k].copy()
        d["code"], d["name"] = code, name
        rows.append(d)
    prices = pd.concat(rows, ignore_index=True)
    prices.to_parquet(out_dir / "prices.parquet", index=False)

    ind_rows = [{"date": dates[0].date(), "code": codes[i], "industry": f"업종{ind[i]:02d}"} for i in range(N)]
    # one point-in-time reclassification
    ind_rows.append({"date": dates[T // 2].date(), "code": codes[1], "industry": f"업종{(ind[1] + 1) % n_industries:02d}"})
    pd.DataFrame(ind_rows).to_csv(out_dir / "industry.csv", index=False)
    return {"T": T, "N": N, "n_rows": len(prices), "late": int(late.sum()), "delisted": int(gone.sum())}
