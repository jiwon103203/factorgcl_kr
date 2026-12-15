"""Read a DataGuide (FnGuide) "Time Series (Company)" export and write the long prices file.

Layout of the export (one sheet):
    a few header rows (Refresh / Frequency / Period ...)
    a row starting with 'Code' : Code | Name | Item Code | Unit | Base Date | (item name) | date1 | date2 | ...
    then one row per (stock, item):  A005930 | 삼성전자 | S100300 | Local/Shares | | 수정주가 | v1 | v2 | ...

Items are recognised by their Korean name (ITEM_MAP); any other item is kept under its own name.  Text items
such as "WICS업종명(소)" can be written as point-in-time industry files (`industry_items`, one file per item,
holding only the dates where a stock's classification changes).  Prices and classifications may sit on
different sheets of the same workbook (`sheet`).
Rows where the close price is empty are dropped: DataGuide leaves prices empty before listing and after
delisting, so the remaining rows define each stock's listing period.  The sheet is streamed (openpyxl
read-only), so memory stays small even for multi-GB exports.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ITEM_MAP = {
    "수정주가": "close", "수정종가": "close", "종가": "close",
    "수정시가": "open", "시가": "open",
    "수정고가": "high", "고가": "high",
    "수정저가": "low", "저가": "low",
    "수정거래량": "volume", "거래량": "volume",
    "거래대금": "value",
    "시가총액": "mktcap",
    "시장구분": "market",
}
NUMERIC = {"open", "high", "low", "close", "volume", "value", "mktcap"}


def _rows(path: Path, sheet: str | int | None = None):
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        if sheet is None:
            sheet = 0
        if isinstance(sheet, int) or str(sheet).isdigit():
            ws = wb[wb.sheetnames[int(sheet)]]
        else:
            ws = wb[sheet]
        yield from ws.iter_rows(values_only=True)
        wb.close()
    else:
        import csv
        for enc in ("utf-8-sig", "cp949"):
            try:
                with open(path, encoding=enc, newline="") as fh:
                    yield from csv.reader(fh)
                return
            except UnicodeDecodeError:
                continue
        raise ValueError(f"cannot decode {path}")


def _to_date(v):
    if isinstance(v, (dt.datetime, dt.date)):
        return pd.Timestamp(v)
    if v in (None, ""):
        return None
    try:
        s = str(v).strip()
        return pd.Timestamp(s[:8]) if s[:8].isdigit() else pd.Timestamp(s)
    except (ValueError, TypeError):
        return None


def _num(vals) -> np.ndarray:
    out = np.full(len(vals), np.nan)
    for i, v in enumerate(vals):
        if v is None or v == "":
            continue
        try:
            out[i] = float(str(v).replace(",", "")) if isinstance(v, str) else float(v)
        except ValueError:
            pass
    return out


def convert_dataguide(src: str | Path, out_prices: str | Path | None, industry_items: dict[str, str | Path] | None = None,
                      sheet: str | int | None = None, batch_stocks: int = 200, log=print) -> dict:
    """industry_items: {item name in column F: output csv path}.  out_prices=None skips the prices file."""
    src = Path(src)
    out_prices = Path(out_prices) if out_prices else None
    industry_items = dict(industry_items or {})
    rows = _rows(src, sheet)
    header = None
    for row in rows:
        if row and str(row[0]).strip() == "Code":
            header = row
            break
    if header is None:
        raise ValueError("no header row starting with 'Code' found: is this a DataGuide Time Series export?")
    date_cols = [(j, _to_date(v)) for j, v in enumerate(header) if j >= 5 and _to_date(v) is not None]
    first_col = date_cols[0][0]
    dates = pd.DatetimeIndex([d for _, d in date_cols])
    log(f"{len(dates)} dates {dates[0].date()} ~ {dates[-1].date()}")

    writer, schema = None, None
    buf: list[pd.DataFrame] = []
    ind_parts: dict[str, list[pd.DataFrame]] = {k: [] for k in industry_items}
    stats = {"stocks": 0, "stocks_with_prices": 0, "rows": 0, "items": set(), "markets": {}}
    cur_code, cur_name, items = None, None, {}

    def flush_stock():
        nonlocal items
        if cur_code is None:
            return
        stats["stocks"] += 1
        df = pd.DataFrame(index=dates)
        for name, vals in items.items():
            col = ITEM_MAP.get(name, name)
            df[col] = _num(vals) if col in NUMERIC else pd.Series(vals, index=dates, dtype=object)
        for item in industry_items:
            if item not in items:
                continue
            ind = pd.Series(["" if v is None else str(v).strip() for v in items[item]], index=dates)
            # change points only; "" marks the start of a gap (e.g. after delisting) and ends the class
            ind = ind[ind.ne(ind.shift(fill_value=""))]
            if len(ind):
                ind_parts[item].append(pd.DataFrame({"date": ind.index, "code": cur_code, "industry": ind.values}))
        items = {}
        if "close" not in df:
            return
        df = df[df["close"].notna()]
        if df.empty:
            return
        stats["stocks_with_prices"] += 1
        if "market" in df:
            for k, v in df["market"].value_counts().items():
                stats["markets"][k] = stats["markets"].get(k, 0) + int(v)
        df.insert(0, "name", cur_name)
        df.insert(0, "code", cur_code)
        df.index.name = "date"
        buf.append(df.reset_index())

    def write_buf(final=False):
        nonlocal writer, schema, buf
        if out_prices is None:
            buf = []
            return
        if not buf or (len(buf) < batch_stocks and not final):
            return
        df = pd.concat(buf, ignore_index=True)
        for c in df.columns:
            if c not in NUMERIC and c != "date":
                df[c] = df[c].astype("string")
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            schema = table.schema
            out_prices.parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(out_prices, schema)
        writer.write_table(table.cast(schema))
        stats["rows"] += len(df)
        buf = []

    for n, row in enumerate(rows):
        if not row or row[0] in (None, ""):
            continue
        code, name, item = str(row[0]).strip(), row[1], row[5]
        if code != cur_code:
            flush_stock()
            write_buf()
            cur_code, cur_name = code, (str(name).strip() if name is not None else "")
            if stats["stocks"] % 500 == 0 and stats["stocks"]:
                log(f"  {stats['stocks']} stocks read")
        item = str(item).strip() if item is not None else str(row[2]).strip()
        stats["items"].add(item)
        items[item] = list(row[first_col: first_col + len(dates)])
    flush_stock()
    write_buf(final=True)
    if writer is not None:
        writer.close()

    stats["items"] = sorted(stats["items"])
    stats["industry_files"] = {}
    for item, path in industry_items.items():
        if not ind_parts[item]:
            log(f"warning: item {item!r} not found; items are {stats['items']}")
            continue
        df = pd.concat(ind_parts[item], ignore_index=True)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        named = df[df["industry"] != ""]
        stats["industry_files"][item] = {"path": str(path), "codes": int(named["code"].nunique()),
                                         "classes": int(named["industry"].nunique()),
                                         "changes": int(len(named) - named["code"].nunique())}
    return stats
