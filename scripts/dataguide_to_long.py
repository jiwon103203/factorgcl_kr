"""DataGuide "Time Series (Company)" export (.xlsx or .csv) -> long prices parquet (+ optional industry.csv).

  python scripts/dataguide_to_long.py --src kse_kdx_raw.xlsx --out data/raw/prices.parquet
  # if the export also has an industry item (e.g. a WICS classification), name it to get industry.csv:
  python scripts/dataguide_to_long.py --src export.xlsx --out data/raw/prices.parquet --industry-item "<item name>"
"""
import argparse
import json
import time

import _bootstrap  # noqa: F401
from factorgcl.data.dataguide import convert_dataguide

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/raw/prices.parquet")
    ap.add_argument("--industry-item", help="name of a text item (column F of the export) holding the industry")
    ap.add_argument("--industry-out", help="default: industry.csv next to --out")
    a = ap.parse_args()
    t0 = time.time()
    stats = convert_dataguide(a.src, a.out, a.industry_item, a.industry_out, log=lambda m: print(m, flush=True))
    stats["seconds"] = round(time.time() - t0)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
