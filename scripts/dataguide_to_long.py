"""DataGuide "Time Series (Company)" export (.xlsx or .csv) -> long prices parquet and/or industry files.

  # prices (sheet 1 by default)
  python scripts/dataguide_to_long.py --src kse_kdx_raw.xlsx --out data/raw/prices.parquet
  # WICS classifications on another sheet -> point-in-time industry files (no prices written)
  python scripts/dataguide_to_long.py --src kse_kdx_raw.xlsx --sheet Sheet2 --no-prices \
      --industry-item "WICS업종명(소)=data/raw/industry.csv" "WICS업종명(중)=data/raw/industry_wics_m.csv"
"""
import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from factorgcl.data.dataguide import convert_dataguide

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--sheet", help="sheet name or 0-based index (default: first sheet)")
    ap.add_argument("--out", default="data/raw/prices.parquet")
    ap.add_argument("--no-prices", action="store_true", help="only write the industry files")
    ap.add_argument("--industry-item", nargs="*", default=[], metavar="ITEM[=FILE]",
                    help="text item(s) in column F holding a classification; default file industry.csv "
                         "next to --out (industry_<n>.csv when several)")
    a = ap.parse_args()
    out = Path(a.out)
    items = {}
    for k, spec in enumerate(a.industry_item):
        name, _, path = spec.partition("=")
        items[name] = path or out.with_name("industry.csv" if len(a.industry_item) == 1 else f"industry_{k}.csv")
    t0 = time.time()
    stats = convert_dataguide(a.src, None if a.no_prices else out, items, a.sheet,
                              log=lambda m: print(m, flush=True))
    stats["seconds"] = round(time.time() - t0)
    print(json.dumps(stats, indent=2, ensure_ascii=False, default=str))
