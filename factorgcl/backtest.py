"""TopK staggered-holding backtest (paper §Investment Simulation) adapted to KRX trading rules.

Every trading day t (after the close) the TopK stocks by predicted Δt-day return are chosen among the
universe; they are bought at the VWAP of t+1 and held Δt days.  Capital is split into Δt tranches, one of
which is rebalanced each day, so every day 1/Δt of the capital turns over (paper: "invest in the TopK
stocks each trading day and sell them after holding for Δt days").

Positions are marked at daily VWAP, so a tranche bought at vwap[t+1] and sold at vwap[t+1+Δt] earns exactly
that holding-period return.  KRX specifics:
  * no buy if the stock is halted or locked limit-up (high == low and |ret| >= limit) on the entry day
  * no sell if halted or locked limit-down on the exit day: the position stays in the tranche
  * a delisted position is frozen at its last price and released as cash (no cost)
Benchmark = equal-weighted universe, daily rebalanced, no costs (paper: equal-weighted CSI300 / CSI500).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BacktestConfig, UniverseSpec
from .data.panel import MARKET_IDS, Panel


# ----------------------------------------------------------------- universe
def size_panel(panel: Panel, metric: str, window: int) -> np.ndarray:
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


def universe_mask(panel: Panel, spec: UniverseSpec, metric: str = "auto", window: int = 20) -> np.ndarray:
    """(T, N) bool, decided with information up to and including day t."""
    if spec.membership:
        if spec.membership not in panel.universes:
            raise KeyError(f"universe {spec.membership!r} not in panel; available {sorted(panel.universes)}")
        return panel.universes[spec.membership].copy()
    if spec.market.upper() == "ALL":
        mk = (panel.market == 1) | (panel.market == 2)
    else:
        mk = panel.market == MARKET_IDS[spec.market.upper()]
    size = np.where(mk & panel.listed, size_panel(panel, metric, window), np.nan)
    if spec.size <= 0:
        return mk & panel.listed
    # rank descending within each day; NaN last
    order = np.argsort(-np.nan_to_num(size, nan=-np.inf), axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(size.shape[0])[:, None]
    ranks[rows, order] = np.arange(size.shape[1])[None, :]
    return (ranks < spec.size) & np.isfinite(size)


# ----------------------------------------------------------------- backtest
def _daily_returns(panel: Panel) -> np.ndarray:
    v = panel.vwap.astype(np.float64)
    r = np.zeros_like(v)
    both = panel.listed[1:] & panel.listed[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.where(both, v[1:] / v[:-1] - 1.0, 0.0)
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def _locks(panel: Panel, thr: float) -> tuple[np.ndarray, np.ndarray]:
    c = panel.close.astype(np.float64)
    ret = np.zeros_like(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = c[1:] / c[:-1] - 1.0
    flat = panel.traded & (panel.high == panel.low)
    return flat & (ret >= thr), flat & (ret <= -thr)


def run_backtest(panel: Panel, scores: np.ndarray, universe: np.ndarray, cfg: BacktestConfig) -> pd.DataFrame:
    """scores: (T, N) prediction known at the close of day t (NaN = no prediction)."""
    T, N = panel.shape
    R = _daily_returns(panel)
    lock_up, lock_dn = _locks(panel, cfg.limit_threshold)
    can_buy = panel.traded & ~lock_up
    can_sell = panel.traded & ~lock_dn
    has = np.isfinite(scores).any(axis=1)
    if not has.any():
        raise ValueError("no predictions")
    sig = np.nonzero(has)[0]
    s0, s_end = sig[0] + 1, min(sig[-1] + 1, T - 1)
    H, K = cfg.hold, cfg.topk

    pos = [dict() for _ in range(H)]       # tranche -> {stock: value}
    cash = [1.0 / H] * H
    rows = []
    prev_nav = 1.0
    for s in range(s0, s_end + 1):
        # 1) mark to market: vwap[s-1] -> vwap[s]
        for p in pos:
            for i in p:
                p[i] *= 1.0 + R[s, i]
        # 2) rebalance the tranche(s) due today with the signal of day t = s-1
        t = s - 1
        due = range(H) if s == s0 else [(s - s0) % H]
        traded_value = 0.0
        if has[t]:
            sc = scores[t]
            ok = universe[t] & can_buy[s] & np.isfinite(sc)
            cand = np.nonzero(ok)[0]
            picks = cand[np.argsort(-sc[cand], kind="stable")[:K]]
            for j in due:
                traded_value += _rebalance(pos, cash, j, picks, s, panel.listed, can_sell, cfg)
        nav = sum(cash) + sum(sum(p.values()) for p in pos)
        # benchmark: EW of the universe known at s-2 (portfolio formed at vwap[s-1])
        bm_members = universe[max(s - 2, 0)] & panel.listed[s - 1]
        bench = float(R[s, bm_members].mean()) if bm_members.any() and s > s0 else 0.0
        rows.append({
            "date": pd.Timestamp(panel.dates[s]), "port_ret": nav / prev_nav - 1.0, "bench_ret": bench,
            "turnover": traded_value / max(prev_nav, 1e-12) / 2.0,
            "n_names": len(set().union(*[p.keys() for p in pos])),
        })
        prev_nav = nav
    out = pd.DataFrame(rows).set_index("date")
    out["excess"] = out["port_ret"] - out["bench_ret"]
    out["nav"] = (1 + out["port_ret"]).cumprod()
    out["bench_nav"] = (1 + out["bench_ret"]).cumprod()
    out["cum_excess"] = out["excess"].cumsum()
    return out


def _rebalance(pos, cash, j, picks, s, listed, can_sell, cfg: BacktestConfig) -> float:
    p = pos[j]
    for i in [i for i in p if not listed[s, i]]:        # delisted: frozen value becomes cash
        cash[j] += p.pop(i)
    locked = {i: v for i, v in p.items() if not can_sell[s, i]}
    free = {i: v for i, v in p.items() if can_sell[s, i]}
    investable = cash[j] + sum(free.values())
    targets = [i for i in picks if i not in locked]
    tgt_val = investable / len(targets) if targets else 0.0
    tgt = {i: tgt_val for i in targets}
    names = set(free) | set(tgt)
    sells = sum(max(free.get(i, 0.0) - tgt.get(i, 0.0), 0.0) for i in names)
    buys = sum(max(tgt.get(i, 0.0) - free.get(i, 0.0), 0.0) for i in names)
    cost = sells * cfg.sell_cost + buys * cfg.buy_cost
    if targets:
        scale = (investable - cost) / investable if investable > 0 else 0.0
        new = {i: v * scale for i, v in tgt.items()}
        cash[j] = 0.0
    else:
        new = {}
        cash[j] = investable - cost
    new.update(locked)
    pos[j] = new
    return sells + buys


# ----------------------------------------------------------------- metrics
def performance(bt: pd.DataFrame, ann: int = 252) -> dict:
    """Excess-return metrics as in the paper (AR, IR, RoMaD of the cumulative excess return, summed like
    Qlib's risk_analysis) plus absolute portfolio statistics."""
    ex = bt["excess"]
    ar = ex.mean() * ann
    vol = ex.std() * np.sqrt(ann)
    cer = ex.cumsum()
    mdd = float((cer - cer.cummax()).min())
    nav = bt["nav"]
    years = len(bt) / ann
    port_cagr = nav.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    bench_cagr = bt["bench_nav"].iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    port_mdd = float((nav / nav.cummax() - 1).min())
    return {
        "AR (excess)": ar, "IR": ar / vol if vol > 0 else np.nan,
        "MDD (excess)": mdd, "RoMaD": ar / abs(mdd) if mdd < 0 else np.nan,
        "CAGR (portfolio)": port_cagr, "CAGR (benchmark)": bench_cagr, "MDD (portfolio)": port_mdd,
        "avg daily turnover": bt["turnover"].mean(), "days": len(bt),
    }


def yearly_table(bt: pd.DataFrame) -> pd.DataFrame:
    g = bt.groupby(bt.index.year)
    return pd.DataFrame({
        "portfolio": g["port_ret"].apply(lambda r: (1 + r).prod() - 1),
        "benchmark": g["bench_ret"].apply(lambda r: (1 + r).prod() - 1),
        "excess (sum)": g["excess"].sum(),
    })
