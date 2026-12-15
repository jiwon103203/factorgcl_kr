"""Turn user-provided long-format files into aligned (date x stock) panels.

Input files (CSV or parquet; Korean column names are accepted, see COLUMN_ALIASES):

prices   (required) one row per (date, code):
         date, code, open, high, low, close, volume       -- adjusted prices / adjusted volume
         value      (recommended) trading value in KRW     -- VWAP = value / volume
         vwap       (optional)   if you already have it
         market     (required unless --meta gives it) KOSPI / KOSDAQ (point-in-time, transfers allowed)
         mktcap     (optional)   market cap, used to build the KOSPI-200 / KOSDAQ-150 like universes
         name       (optional)   used to drop preferred shares, SPACs, REITs
         exclude    (optional)   1/True rows are dropped (e.g. 관리종목 you want out)
industry (needed for the prior factors) code, industry [, date] -- with `date` it is an as-of table
universe (optional) date, code, universe               -- index membership snapshots (e.g. KOSPI200)
meta     (optional) code, market [, name]              -- static fallback when prices has no market/name
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "일자", "날짜", "거래일", "기준일", "trd_dd"],
    "code": ["code", "종목코드", "코드", "단축코드", "symbol", "ticker", "isu_cd", "isu_srt_cd"],
    "name": ["name", "종목명", "isu_nm", "isu_abbrv"],
    "market": ["market", "시장", "시장구분", "거래소", "mkt_nm"],
    "open": ["open", "시가", "수정시가"],
    "high": ["high", "고가", "수정고가"],
    "low": ["low", "저가", "수정저가"],
    "close": ["close", "종가", "수정종가", "수정주가"],
    "volume": ["volume", "거래량", "수정거래량"],
    "value": ["value", "거래대금", "trading_value", "amount"],
    "vwap": ["vwap"],
    "mktcap": ["mktcap", "시가총액", "market_cap", "marcap"],
    "exclude": ["exclude", "제외"],
    "industry": ["industry", "업종", "업종명", "산업", "sector", "wics"],
    "universe": ["universe", "index", "지수", "지수명"],
}

# DataGuide 시장구분: KS = KOSPI, KQ = KOSDAQ, EX = not listed (delisted / before listing)
KOSPI_ALIASES = {"KOSPI", "코스피", "유가증권", "유가증권시장", "KSE", "STK", "KS"}
KOSDAQ_ALIASES = {"KOSDAQ", "코스닥", "KOSDAQ GLOBAL", "코스닥글로벌", "KSQ", "KQ"}
MARKET_CODES = {"KOSPI": 1, "KOSDAQ": 2}

# Names that are not ordinary common stock.
# REITs end in "리츠" (신한알파리츠, 롯데리츠); a bare "리츠" would also hit 메리츠화재, 블리츠웨이 ...
EXCLUDE_NAME_PATTERN = re.compile(r"(?:스팩|SPAC|리츠$|REIT|인프라투융자|ETF|ETN)", re.IGNORECASE)
# Preferred shares ("삼성전자우", "현대차2우B", "...(전환)").  Only applied when the code does not end
# in '0' so that common stocks whose names end in '우' (e.g. "미래에셋대우") are kept.
PREFERRED_NAME_PATTERN = re.compile(r"(?:\d?우[A-Z]?$|\(전환\)$|우선주)")

PRICE_FIELDS = ["open", "high", "low", "close"]


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, encoding=enc, dtype={0: str})
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path}")


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {}
    for canon, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            lookup[a.lower()] = canon
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in lookup and lookup[key] not in rename.values():
            rename[col] = lookup[key]
    return df.rename(columns=rename)


def normalise_code(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.upper()
    s = s.str.replace(r"^A(?=[0-9A-Z]{6}$)", "", regex=True)  # DataGuide style 'A005930'
    s = s.str.replace(r"\.0$", "", regex=True)
    return s.where(~s.str.fullmatch(r"\d{1,6}"), s.str.zfill(6))


def normalise_market(s: pd.Series) -> pd.Series:
    u = s.astype(str).str.strip().str.upper()
    out = pd.Series("OTHER", index=s.index)
    out[u.isin({m.upper() for m in KOSPI_ALIASES})] = "KOSPI"
    out[u.isin({m.upper() for m in KOSDAQ_ALIASES})] = "KOSDAQ"
    return out


def _to_wide(df: pd.DataFrame, col: str, dates, codes) -> pd.DataFrame:
    return df.pivot(index="date", columns="code", values=col).reindex(index=dates, columns=codes)


def _asof_wide(long: pd.DataFrame, value_col: str, dates, codes, fill_value) -> pd.DataFrame:
    """Snapshot table (date, code, value) -> panel where each snapshot holds until the next one."""
    wide = long.pivot_table(index="date", columns="code", values=value_col, aggfunc="last")
    idx = wide.index.union(pd.DatetimeIndex(dates))
    wide = wide.reindex(index=idx).ffill().reindex(index=dates, columns=codes)
    return wide.fillna(fill_value)


def prepare_panel(
    prices_path: str | Path,
    industry_path: str | Path | None,
    out_dir: str | Path,
    universe_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    start: str | None = None,
    end: str | None = None,
    preferred_by_code: bool = True,
    industry_backfill: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # ------------------------------------------------------------------ prices
    df = standardise_columns(read_table(prices_path))
    missing = [c for c in ["date", "code", *PRICE_FIELDS, "volume"] if c not in df.columns]
    if missing:
        raise ValueError(f"prices file is missing columns {missing}; got {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"].astype(str), format="mixed")
    df["code"] = normalise_code(df["code"])
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    for c in [*PRICE_FIELDS, "volume", "value", "vwap", "mktcap"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    report["rows_in"] = int(len(df))

    if meta_path is not None:
        meta = standardise_columns(read_table(meta_path))
        meta["code"] = normalise_code(meta["code"])
        meta = meta.drop_duplicates("code", keep="last").set_index("code")
        for c in ("market", "name"):
            if c not in df.columns and c in meta.columns:
                df[c] = df["code"].map(meta[c])
    if "market" not in df.columns:
        raise ValueError("No market column: add it to the prices file or pass a meta file (code, market).")
    df["market"] = normalise_market(df["market"])

    # ---- drop non-common-stock securities
    drop = pd.Series(False, index=df.index)
    if "name" in df.columns:
        nm = df["name"].astype(str).str.strip()
        drop |= nm.str.contains(EXCLUDE_NAME_PATTERN)
        drop |= nm.str.contains(PREFERRED_NAME_PATTERN) & ~df["code"].str.endswith("0")
    if preferred_by_code:
        numeric = df["code"].str.fullmatch(r"\d{6}")
        drop |= numeric & ~df["code"].str.endswith("0")
    if "exclude" in df.columns:
        drop |= df["exclude"].fillna(0).astype(bool)
    dropped_codes = sorted(df.loc[drop, "code"].unique().tolist())
    report["excluded_codes"] = len(dropped_codes)
    df = df[~drop]
    other = df["market"] == "OTHER"
    report["rows_other_market"] = int(other.sum())  # KONEX etc.
    df = df.sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last")

    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    codes = sorted(df["code"].unique().tolist())
    T, N = len(dates), len(codes)
    report.update(n_dates=T, n_codes=N, first_date=str(dates[0].date()), last_date=str(dates[-1].date()))

    first = df.groupby("code")["date"].min().reindex(codes)
    last = df.groupby("code")["date"].max().reindex(codes)
    d = dates.values[:, None]
    listed = (d >= first.values[None, :]) & (d <= last.values[None, :])

    close = _to_wide(df, "close", dates, codes)
    close = close.where(close > 0)
    volume = _to_wide(df, "volume", dates, codes).fillna(0.0).clip(lower=0)
    traded = listed & close.notna().values & (volume.values > 0)

    close_f = close.ffill().where(listed)
    panels = {"close": close_f}
    for c in ("open", "high", "low"):
        w = _to_wide(df, c, dates, codes)
        w = w.where((w > 0) & traded, close_f)  # flat bar on non-traded days
        panels[c] = w
    hi = np.fmax.reduce([panels["high"].values, panels["open"].values, close_f.values])
    lo = np.fmin.reduce([panels["low"].values, panels["open"].values, close_f.values])
    fixed = (hi != panels["high"].values) | (lo != panels["low"].values)
    bad_ohlc = int((fixed & traded).sum())
    panels["high"] = pd.DataFrame(hi, index=dates, columns=codes).where(listed)
    panels["low"] = pd.DataFrame(lo, index=dates, columns=codes).where(listed)
    report["ohlc_fixed_cells"] = bad_ohlc

    # ---- VWAP
    typical = (panels["high"] + panels["low"] + panels["close"]) / 3.0
    if "vwap" in df.columns:
        vwap = _to_wide(df, "vwap", dates, codes)
        source = "vwap column"
    elif "value" in df.columns:
        value_w = _to_wide(df, "value", dates, codes)
        vwap = value_w / volume.where(volume > 0)
        source = "value / volume"
    else:
        vwap = typical.copy()
        source = "typical price (H+L+C)/3 -- no value column given"
    tol = 0.01
    ok = (vwap >= panels["low"] * (1 - tol)) & (vwap <= panels["high"] * (1 + tol)) & pd.DataFrame(traded, index=dates, columns=codes)
    n_traded = int(traded.sum())
    report["vwap_source"] = source
    report["vwap_fallback_share"] = float(1 - (ok.values.sum() / max(n_traded, 1)))
    vwap = vwap.where(ok, typical).clip(lower=panels["low"], upper=panels["high"])
    vwap = vwap.where(traded, close_f)
    panels["vwap"] = vwap

    if "value" in df.columns:
        value = _to_wide(df, "value", dates, codes).fillna(0.0)
    else:
        value = (vwap * volume).where(traded, 0.0)
    if "mktcap" in df.columns:
        mktcap = _to_wide(df, "mktcap", dates, codes).ffill().where(listed)
    else:
        mktcap = None

    mkt = df[["date", "code", "market"]].copy()
    mkt["m"] = mkt["market"].map(MARKET_CODES).fillna(0).astype(np.int8)
    market = _to_wide(mkt, "m", dates, codes).ffill().where(listed).fillna(0).astype(np.int8)

    names = None
    if "name" in df.columns:
        names = np.array(df.groupby("code")["name"].last().reindex(codes).astype(str).tolist(), dtype=str)

    # ---------------------------------------------------------------- industry
    if industry_path is None:
        ind = pd.DataFrame({"code": pd.Series(dtype=str), "industry": pd.Series(dtype=str)})
    else:
        ind = standardise_columns(read_table(industry_path))
    if not {"code", "industry"} <= set(ind.columns):
        raise ValueError(f"industry file needs columns code, industry; got {list(ind.columns)}")
    ind["code"] = normalise_code(ind["code"])
    ind["industry"] = ind["industry"].astype("string").str.strip()
    blank = ind["industry"].isna() | ind["industry"].isin(["", "nan", "None"])
    industry_names = sorted(ind.loc[~blank, "industry"].unique().tolist())
    # a blank entry is an explicit "no classification from this date" (-1), not a missing snapshot
    ind["ind_id"] = ind["industry"].map({n: i for i, n in enumerate(industry_names)}).astype(float)
    ind.loc[blank, "ind_id"] = -1.0
    if industry_path is None:
        industry = pd.DataFrame(np.nan, index=dates, columns=codes)
        report["industry_mode"] = "NONE: no industry file -> the prior-beta module gets no hyperedges"
    elif "date" in ind.columns:
        ind["date"] = pd.to_datetime(ind["date"].astype(str), format="mixed")
        industry = _asof_wide(ind, "ind_id", dates, codes, np.nan)
        if industry_backfill:
            industry = industry.bfill()
        report["industry_mode"] = "point-in-time" + (" (+backfill)" if industry_backfill else "")
    else:
        static = ind.drop_duplicates("code", keep="last").set_index("code")["ind_id"].reindex(codes)
        industry = pd.DataFrame(np.repeat(static.values[None, :], T, axis=0), index=dates, columns=codes)
        report["industry_mode"] = "static (look-ahead risk: today's classification applied to the past)"
    industry = industry.where(listed).fillna(-1).astype(np.int16)
    covered = (industry.values >= 0) & traded
    report["n_industries"] = len(industry_names)
    report["industry_coverage"] = float(covered.sum() / max(n_traded, 1))

    # ---------------------------------------------------------------- universe
    universes = {}
    if universe_path is not None:
        uni = standardise_columns(read_table(universe_path))
        uni["code"] = normalise_code(uni["code"])
        uni["date"] = pd.to_datetime(uni["date"].astype(str), format="mixed")
        uni["one"] = 1.0
        for uname, g in uni.groupby("universe"):
            snap = g.pivot_table(index="date", columns="code", values="one", aggfunc="last").fillna(0.0)
            idx = snap.index.union(dates)
            snap = snap.reindex(index=idx).ffill().reindex(index=dates, columns=codes).fillna(0.0)
            universes[str(uname)] = (snap.values > 0) & listed
        report["universes"] = sorted(universes)

    # -------------------------------------------------------------------- save
    arrays = {
        "dates": dates.values.astype("datetime64[D]"),
        "codes": np.array(codes),
        "listed": listed,
        "traded": traded,
        "volume": volume.values.astype(np.float32),
        "value": value.values.astype(np.float32),
        "market": market.values,
        "industry": industry.values,
    }
    for k in ("open", "high", "low", "close", "vwap"):
        arrays[k] = panels[k].values.astype(np.float32)
    if mktcap is not None:
        arrays["mktcap"] = mktcap.values.astype(np.float32)
    if names is not None:
        arrays["names"] = names
    for uname, m in universes.items():
        arrays[f"universe__{uname}"] = m
    np.savez_compressed(out_dir / "panel.npz", **arrays)
    meta_out = {"industry_names": industry_names, "report": report, "excluded_codes": dropped_codes}
    (out_dir / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
