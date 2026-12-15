"""Raw user files -> aligned panel (panel.npz + meta.json).  See README §데이터 형식."""
import argparse
import json

import _bootstrap  # noqa: F401
from factorgcl.data.prepare import prepare_panel

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", required=True, help="CSV/parquet, long format (date, code, OHLC, volume, ...)")
    ap.add_argument("--industry", help="CSV/parquet: code, industry [, date]; without it the prior-beta "
                    "module has no hyperedges (only for checks / GRU baseline)")
    ap.add_argument("--universe", help="optional CSV/parquet: date, code, universe (index membership snapshots)")
    ap.add_argument("--meta", help="optional CSV/parquet: code, market [, name] when prices lacks them")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--no-preferred-by-code", action="store_true",
                    help="do not drop 6-digit codes that do not end in 0 (preferred shares)")
    ap.add_argument("--industry-backfill", action="store_true",
                    help="use the first known industry for earlier dates (introduces look-ahead)")
    a = ap.parse_args()
    rep = prepare_panel(a.prices, a.industry, a.out, a.universe, a.meta, a.start, a.end,
                        preferred_by_code=not a.no_preferred_by_code, industry_backfill=a.industry_backfill)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
