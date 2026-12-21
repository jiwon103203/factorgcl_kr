"""Backtest timing, costs and KRX trading constraints on a hand-made panel."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from factorgcl.backtest import performance, run_backtest, universe_mask
from factorgcl.config import BacktestConfig, UniverseSpec, load_config
from factorgcl.data.panel import EOK, Panel


def toy_panel(T=40, N=3, growth=(0.01, 0.0, 0.0)):
    px = np.ones((T, N)) * 1000.0
    for i, g in enumerate(growth):
        px[:, i] = 1000.0 * (1 + g) ** np.arange(T)
    px = px.astype(np.float32)
    ones = np.ones((T, N), dtype=bool)
    return Panel(
        dates=pd.bdate_range("2020-01-01", periods=T).values.astype("datetime64[D]"),
        codes=np.array([f"{i:06d}" for i in range(N)]),
        open=px.copy(), high=px * 1.01, low=px * 0.99, close=px.copy(), vwap=px.copy(),
        volume=np.full((T, N), 1000.0, dtype=np.float32), value=px * 1000, listed=ones.copy(), traded=ones.copy(),
        market=np.ones((T, N), dtype=np.int8), industry=np.zeros((T, N), dtype=np.int16), industry_names=["x"],
    )


def scores_from(T, N, first, best=0):
    S = np.full((T, N), np.nan)
    S[first:] = 0.0
    S[first:, best] = 1.0
    return S


def test_entry_is_next_day_vwap_and_returns_accrue_after():
    p = toy_panel()
    T, N = p.shape
    cfg = BacktestConfig(topk=1, hold=1, buy_cost=0, sell_cost=0)
    bt = run_backtest(p, scores_from(T, N, 10), np.ones((T, N), bool), cfg)
    assert bt.index[0] == pd.Timestamp(p.dates[11])          # signal at day 10, trade at vwap of day 11
    assert bt["port_ret"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(bt["port_ret"].iloc[1:], 0.01, atol=1e-6)
    assert np.allclose(bt["bench_ret"].iloc[1:], 0.01 / 3, atol=1e-6)


def test_costs_are_charged_on_turnover_only():
    p = toy_panel()
    T, N = p.shape
    cfg = BacktestConfig(topk=1, hold=1, buy_cost=0.001, sell_cost=0.002)
    bt = run_backtest(p, scores_from(T, N, 10), np.ones((T, N), bool), cfg)
    assert bt["port_ret"].iloc[0] == pytest.approx(-0.001, rel=1e-6)
    # same pick every day -> no trades after the first day
    assert np.allclose(bt["port_ret"].iloc[1:], 0.01, atol=1e-6)


def test_locked_limit_up_cannot_be_bought_and_halted_cannot_be_sold():
    p = toy_panel()
    T, N = p.shape
    p.high[11, 0] = p.low[11, 0] = p.close[11, 0] = p.close[10, 0] * 1.3
    cfg = BacktestConfig(topk=1, hold=1, buy_cost=0, sell_cost=0)
    bt = run_backtest(p, scores_from(T, N, 10), np.ones((T, N), bool), cfg)
    assert bt["port_ret"].iloc[1] == pytest.approx(0.0, abs=1e-9)  # bought the flat runner-up on day 11

    p = toy_panel(growth=(0.0, 0.0, -0.01))
    S = scores_from(T, N, 10, best=2)
    S[11:, 2] = -1.0                                            # after day 10 we want to exit stock 2
    p.traded[12:15, 2] = False                                  # ... but it is halted for three days
    bt = run_backtest(p, S, np.ones((T, N), bool), cfg)
    held = bt.loc[pd.Timestamp(p.dates[13]), "port_ret"]
    assert held == pytest.approx(-0.01, rel=1e-4)               # still exposed while halted


def test_universe_top_n_by_size_is_point_in_time():
    p = toy_panel(growth=(0.05, 0.0, 0.0))
    p.market[:, 2] = 2
    m = universe_mask(p, UniverseSpec(market="KOSPI", size=1), metric="value", window=1)
    assert not m[:, 2].any()                                    # KOSDAQ stock never in the KOSPI universe
    assert m[5:, 0].all()                                       # the growing stock becomes the largest


def test_universe_mktcap_limits_apply_before_top_n():
    p = toy_panel(growth=(0.05, 0.0, 0.0))
    T, N = p.shape
    caps = np.tile(np.array([1000.0, 3000.0, 50.0]) * EOK, (T, 1)).astype(np.float32)   # 억원 -> 원
    p = dataclasses.replace(p, mktcap=caps, universes={"IDX": np.ones((T, N), bool)})
    m = universe_mask(p, UniverseSpec(market="KOSPI", size=0, min_mktcap=100))
    assert m[:, :2].all() and not m[:, 2].any()
    # the largest stock is above the cap, so top-1 is the largest stock under it (not an empty universe)
    m = universe_mask(p, UniverseSpec(market="KOSPI", size=1, max_mktcap=2000), metric="mktcap")
    assert m[:, 0].all() and not m[:, 1:].any()
    m = universe_mask(p, UniverseSpec(membership="IDX", min_mktcap=100, max_mktcap=2000))
    assert m[:, 0].all() and not m[:, 1:].any()
    assert universe_mask(p, UniverseSpec(market="KOSPI", size=0)).all()


def test_mktcap_limits_in_config(tmp_path):
    (tmp_path / "c.yaml").write_text(
        "backtest:\n  universes:\n    kosdaq_mid: {market: KOSDAQ, size: 0, min_mktcap: 500, max_mktcap: 10000}\n",
        encoding="utf-8")
    cfg = load_config(tmp_path / "c.yaml", ["data.min_mktcap=300"])
    assert cfg.data.min_mktcap == 300 and cfg.data.max_mktcap == 0
    spec = cfg.backtest.universes["kosdaq_mid"]
    assert (spec.min_mktcap, spec.max_mktcap) == (500, 10000)


def test_performance_keys():
    p = toy_panel()
    T, N = p.shape
    bt = run_backtest(p, scores_from(T, N, 10), np.ones((T, N), bool), BacktestConfig(topk=1, hold=5))
    perf = performance(bt)
    assert perf["AR (excess)"] > 0 and perf["days"] == len(bt)
