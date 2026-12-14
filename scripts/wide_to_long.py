"""Merge wide exports (rows = dates, columns = stock codes; one file per field) into the long prices file.

Typical for Excel add-in exports such as DataGuide: save one sheet per item as CSV, keep one header row of
stock codes (delete the extra header rows: names, item names, frequency, ...) and the date column first.

  python scripts/wide_to_long.py --out data/raw/prices.parquet \
      --field open=open.csv high=high.csv low=low.csv close=close.csv volume=volume.csv \
              value=value.csv mktcap=mktcap.csv market=market.csv
Fields may be numeric (prices) or text (market).  Cells that are empty in every field are dropped.
"""
import argparse
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401
from factorgcl.data.prepare import read_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", nargs="+", required=True, metavar="name=path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = []
    for item in a.field:
        name, _, path = item.partition("=")
        w = read_table(path)
        w = w.rename(columns={w.columns[0]: "date"})
        long = w.melt(id_vars="date", var_name="code", value_name=name)
        parts.append(long.set_index(["date", "code"])[name])
    df = pd.concat(parts, axis=1).dropna(how="all").reset_index()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (df.to_parquet(out, index=False) if out.suffix == ".parquet" else df.to_csv(out, index=False))
    print(f"{len(df):,} rows, {df['code'].nunique():,} codes, {df['date'].min()} ~ {df['date'].max()} -> {out}")


if __name__ == "__main__":
    main()
