"""Data preparation rules and absence of look-ahead."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from factorgcl.config import DataConfig, RollingConfig, load_config
from factorgcl.data.dataset import CrossSectionData
from factorgcl.data.panel import EOK, Panel, size_panel
from factorgcl.data.prepare import normalise_code, prepare_panel
from factorgcl.rolling import lookahead_gap, make_windows


def test_codes_are_normalised():
    s = normalise_code(pd.Series(["A005930", "5930", "005930", 35720, "0008Z0"]))
    assert s.tolist() == ["005930", "005930", "005930", "035720", "0008Z0"]


def test_prepare_filters_and_point_in_time_fields(small_panel_dir):
    p = Panel.load(small_panel_dir)
    codes = list(p.codes)
    for bad in ("100005", "100017", "900010"):          # preferred shares and a SPAC
        assert bad not in codes
    # stock #5 moves KOSDAQ -> KOSPI half way: market is point-in-time
    j = codes.index("100050")
    m = p.market[p.listed[:, j], j]
    assert m[0] == 2 and m[-1] == 1
    # stock #1 is reclassified at T//2 and keeps its old industry before that
    j = codes.index("100010")
    ind = p.industry[:, j]
    T = len(p.dates)
    assert ind[T // 2 - 1] != ind[T // 2] and ind[T // 2] == ind[-1]
    # halted days: listed but not traded, flat bar at the previous close
    halted = p.listed & ~p.traded
    assert halted.any()
    assert np.allclose(p.high[halted], p.low[halted])


def test_korean_column_names_and_static_industry(small_raw, tmp_path):
    df = pd.read_parquet(small_raw / "prices.parquet")
    df = df.rename(columns={"date": "일자", "code": "종목코드", "name": "종목명", "market": "시장구분", "open": "수정시가",
                            "high": "수정고가", "low": "수정저가", "close": "수정주가", "volume": "수정거래량",
                            "value": "거래대금", "mktcap": "시가총액"})
    df["종목코드"] = "A" + df["종목코드"]
    df["시장구분"] = df["시장구분"].map({"KOSPI": "유가증권시장", "KOSDAQ": "코스닥"})
    df.to_csv(tmp_path / "prices.csv", index=False, encoding="cp949")
    ind = pd.read_csv(small_raw / "industry.csv", dtype={"code": str}).drop(columns="date")
    ind.rename(columns={"code": "종목코드", "industry": "업종명"}).to_csv(tmp_path / "ind.csv", index=False)
    rep = prepare_panel(tmp_path / "prices.csv", tmp_path / "ind.csv", tmp_path / "out")
    assert rep["industry_mode"].startswith("static")
    p = Panel.load(tmp_path / "out")
    assert set(np.unique(p.market)) <= {0, 1, 2} and (p.market == 1).any() and (p.market == 2).any()
    assert p.mktcap is not None


def _perturbed(p: Panel, after: int, fields=("open", "high", "low", "close", "vwap", "volume"), seed=0):
    rng = np.random.default_rng(seed)
    kw = {}
    for f in fields:
        a = getattr(p, f).copy()
        a[after:] *= rng.uniform(0.5, 1.5, a[after:].shape).astype(a.dtype)
        kw[f] = a
    tr = p.traded.copy()
    tr[after:] = rng.random(tr[after:].shape) < 0.5
    kw["traded"] = tr
    return dataclasses.replace(p, **kw)


@pytest.mark.parametrize("t", [150, 300])
def test_features_and_eligibility_use_no_future_data(small_panel_dir, t):
    cfg = DataConfig()
    p = Panel.load(small_panel_dir)
    a = CrossSectionData(p, cfg)
    b = CrossSectionData(_perturbed(p, t + 1), cfg)
    for d in (a, b):
        d.set_normalizer(np.zeros(6), np.ones(6))
    assert bool((a.eligible[t] == b.eligible[t]).all())
    da, db = a.day(t), b.day(t)
    assert np.array_equal(da["idx"].numpy(), db["idx"].numpy())
    assert np.allclose(da["x"].numpy(), db["x"].numpy())


def test_labels_only_use_the_label_window(small_panel_dir):
    cfg = DataConfig()
    p = Panel.load(small_panel_dir)
    t = 200
    a = CrossSectionData(p, cfg)
    idx = a.eligible[t].nonzero().squeeze(1)
    ya = a.raw_labels(t, idx)
    far = CrossSectionData(_perturbed(p, t + 2 + max(cfg.horizons), fields=("vwap",)), cfg)
    assert np.allclose(ya.numpy(), far.raw_labels(t, idx).numpy(), equal_nan=True)
    near = CrossSectionData(_perturbed(p, t + 1, fields=("vwap",)), cfg)
    assert not np.allclose(ya.numpy(), near.raw_labels(t, idx).numpy(), equal_nan=True)
    # labels start at t+1: today's vwap is not part of the label
    same_t = CrossSectionData(dataclasses.replace(p, vwap=np.where(np.arange(p.shape[0])[:, None] == t, p.vwap * 2, p.vwap)), cfg)
    assert np.allclose(ya.numpy(), same_t.raw_labels(t, idx).numpy(), equal_nan=True)


def test_rolling_windows_are_purged(small_panel_dir):
    cfg = DataConfig()
    p = Panel.load(small_panel_dir)
    r = RollingConfig(test_start="2017-07-01", test_end="2017-12-31", train_months=12, valid_months=3, test_months=3)
    gap = lookahead_gap(cfg)
    ws = make_windows(p.dates, r, cfg)
    assert len(ws) == 2
    for w in ws:
        assert w.train_days.max() + gap < w.valid_days.min()
        assert w.valid_days.max() + gap < w.test_days.min()
        assert w.train_days.max() + 1 + max(cfg.horizons) < w.valid_days.min()
        assert w.train_days.max() + cfg.future_len < w.valid_days.min()


@pytest.mark.parametrize("name,code,dropped", [
    ("메리츠화재해상보험(주)", "000060", False), ("메리츠금융지주", "138040", False),
    ("블리츠웨이엔터테인먼트", "000000", False), ("미래에셋대우", "006800", False),
    ("신한알파리츠", "293940", True), ("엔에이치스팩29호", "123450", True),
    ("삼성전자우", "005935", True), ("현대차2우B", "005387", True),
])
def test_security_name_filters(name, code, dropped):
    from factorgcl.data.prepare import EXCLUDE_NAME_PATTERN, PREFERRED_NAME_PATTERN
    hit = bool(EXCLUDE_NAME_PATTERN.search(name)) or (bool(PREFERRED_NAME_PATTERN.search(name)) and not code.endswith("0"))
    hit = hit or not code.endswith("0")
    assert hit == dropped


def test_rank_labels_and_eval_labels(small_panel_dir):
    p = Panel.load(small_panel_dir)
    a = CrossSectionData(p, DataConfig(label_norm="rank"))
    a.set_normalizer(np.zeros(6), np.ones(6))
    b = a.day(200)
    y, ye = b["y"].numpy(), b["y_eval"].numpy()
    m = np.isfinite(y[:, 0])
    assert abs(y[m, 0].mean()) < 1e-5 and abs(y[m, 0].std() - 1) < 0.05
    # same ordering as the z-scored evaluation label, which is unchanged by the training choice
    assert np.corrcoef(np.argsort(np.argsort(y[m, 0])), np.argsort(np.argsort(ye[m, 0])))[0, 1] > 0.99
    z = CrossSectionData(p, DataConfig())
    z.set_normalizer(np.zeros(6), np.ones(6))
    assert np.allclose(z.day(200)["y"].numpy(), ye, equal_nan=True)


def test_blank_industry_means_unclassified(small_raw, tmp_path):
    ind = pd.read_csv(small_raw / "industry.csv", dtype={"code": str})
    T = pd.read_parquet(small_raw / "prices.parquet")["date"].sort_values().unique()
    gap = pd.DataFrame([{"date": pd.Timestamp(T[300]).date(), "code": "100020", "industry": ""}])
    pd.concat([ind, gap]).to_csv(tmp_path / "ind.csv", index=False)
    prepare_panel(small_raw / "prices.parquet", tmp_path / "ind.csv", tmp_path / "out")
    p = Panel.load(tmp_path / "out")
    j = list(p.codes).index("100020")
    assert p.industry[299, j] >= 0 and (p.industry[300:, j] == -1).all()
    assert "" not in p.industry_names and "nan" not in p.industry_names


def test_mktcap_limit_on_training_universe(small_panel_dir):
    p = Panel.load(small_panel_dir)
    t = 200
    base = CrossSectionData(p, DataConfig())
    cap = size_panel(p, "mktcap", 20)[t]
    e0 = base.eligible[t].numpy()
    cut = float(np.median(cap[e0])) / EOK                       # 억원; about half of the cross-section
    lo = CrossSectionData(p, DataConfig(min_mktcap=cut))
    hi = CrossSectionData(p, DataConfig(max_mktcap=cut))
    e_lo, e_hi = lo.eligible[t].numpy(), hi.eligible[t].numpy()
    assert 0 < e_lo.sum() < e0.sum() and not (e_lo & ~e0).any()
    assert (cap[e_lo] >= cut * EOK).all() and (cap[e0 & ~e_lo] < cut * EOK).all()
    assert ((e_lo | e_hi) == e0).all()                           # the two halves cover the unfiltered universe
    assert "stocks per day" in lo.universe_note and base.universe_note == ""
    lo.set_normalizer(np.zeros(6), np.ones(6))
    assert lo.day(t)["idx"].numel() == e_lo.sum()


def test_mktcap_limit_uses_no_future_data(small_panel_dir):
    p = Panel.load(small_panel_dir)
    t = 200
    cfg = DataConfig(min_mktcap=float(np.nanmedian(p.mktcap[t])) / EOK)
    fields = ("open", "high", "low", "close", "vwap", "volume", "mktcap")
    a = CrossSectionData(p, cfg)
    b = CrossSectionData(_perturbed(p, t + 1, fields=fields), cfg)
    assert bool((a.eligible[t] == b.eligible[t]).all())
    c = CrossSectionData(_perturbed(p, t, fields=("mktcap",)), cfg)  # day t itself is known at its close
    assert not bool((a.eligible[t] == c.eligible[t]).all())


def test_mktcap_limit_checks_the_column(small_panel_dir):
    p = Panel.load(small_panel_dir)
    with pytest.raises(ValueError, match="mktcap"):
        CrossSectionData(dataclasses.replace(p, mktcap=None), DataConfig(min_mktcap=500))
    with pytest.raises(ValueError, match="원"):                   # 백만원 units
        CrossSectionData(dataclasses.replace(p, mktcap=p.mktcap / 1e6), DataConfig(min_mktcap=500))
    with pytest.raises(ValueError, match="invalid"):
        CrossSectionData(p, DataConfig(min_mktcap=1000, max_mktcap=500))


def test_top_n_mktcap_on_training_universe(small_panel_dir):
    from factorgcl.backtest import universe_mask
    from factorgcl.config import UniverseSpec

    p = Panel.load(small_panel_dir)
    n = 30
    base = CrossSectionData(p, DataConfig(min_stocks=10))
    top = CrossSectionData(p, DataConfig(top_n_mktcap=n, min_stocks=10))
    e0, e1 = base.eligible.numpy(), top.eligible.numpy()
    days = e0.any(axis=1)
    assert not (e1 & ~e0).any() and (e1.sum(axis=1) <= n).all()
    assert (e1.sum(axis=1)[days] < e0.sum(axis=1)[days]).all()
    # the same stocks as the backtest universe {market: ALL, size: n}, minus the ineligible ones
    uni = universe_mask(p, UniverseSpec(market="ALL", size=n), metric="mktcap", window=20)
    assert (e1 == (e0 & uni)).all()
    cap = size_panel(p, "mktcap", 20)
    t = 200
    assert cap[t][e1[t]].min() >= cap[t][e0[t] & ~e1[t]].max()   # every kept stock outranks every dropped one
    assert "top 30" in top.universe_note and "stocks per day" in top.universe_note


def test_top_n_mktcap_applies_after_the_eok_limits(small_panel_dir):
    p = Panel.load(small_panel_dir)
    t = 200
    cap = size_panel(p, "mktcap", 20)
    base = CrossSectionData(p, DataConfig(min_stocks=10))
    hi = float(np.sort(cap[t][base.eligible[t].numpy()])[-5]) / EOK   # drop the 4 largest stocks on day t
    both = CrossSectionData(p, DataConfig(max_mktcap=hi, top_n_mktcap=20, min_stocks=10))
    e = both.eligible[t].numpy()
    assert 0 < e.sum() <= 20 and (cap[t][e] <= hi * EOK).all()
    assert "억원" in both.universe_note and "top 20" in both.universe_note


def test_top_n_mktcap_uses_no_future_data(small_panel_dir):
    p = Panel.load(small_panel_dir)
    t = 200
    cfg = DataConfig(top_n_mktcap=30, min_stocks=10)
    a = CrossSectionData(p, cfg)
    b = CrossSectionData(_perturbed(p, t + 1, fields=("open", "high", "low", "close", "vwap", "volume", "mktcap")), cfg)
    assert bool((a.eligible[t] == b.eligible[t]).all())
    j = int(np.flatnonzero(CrossSectionData(p, DataConfig(min_stocks=10)).eligible[t].numpy() & ~a.eligible[t].numpy())[0])
    cap = p.mktcap.copy()
    cap[t, j] *= 1000                                            # day t itself is known at its close
    c = CrossSectionData(dataclasses.replace(p, mktcap=cap), cfg)
    assert bool(c.eligible[t, j]) and not bool(a.eligible[t, j])


def test_top_n_mktcap_checks(small_panel_dir):
    p = Panel.load(small_panel_dir)
    with pytest.raises(ValueError, match="mktcap"):
        CrossSectionData(dataclasses.replace(p, mktcap=None), DataConfig(top_n_mktcap=30, min_stocks=10))
    with pytest.raises(ValueError, match="min_stocks"):
        CrossSectionData(p, DataConfig(top_n_mktcap=30))          # default min_stocks = 50
    with pytest.raises(ValueError, match="invalid"):
        CrossSectionData(p, DataConfig(top_n_mktcap=-1, min_stocks=10))
    cfg = load_config(None, ["data.top_n_mktcap=300"])
    assert cfg.data.top_n_mktcap == 300 and cfg.data.min_mktcap == 0
