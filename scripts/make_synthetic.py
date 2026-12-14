"""Write a synthetic raw dataset (prices.parquet, industry.csv) for smoke tests."""
import argparse
import json

import _bootstrap  # noqa: F401
from factorgcl.data.synthetic import make_synthetic

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic/raw")
    ap.add_argument("--stocks", type=int, default=400)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2019-12-31")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(json.dumps(make_synthetic(a.out, a.stocks, a.start, a.end, seed=a.seed), indent=2))
