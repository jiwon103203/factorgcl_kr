#!/usr/bin/env bash
# End-to-end smoke test on synthetic data (CPU, roughly 10-30 minutes).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/make_synthetic.py --out data/synthetic/raw
python scripts/prepare_data.py --prices data/synthetic/raw/prices.parquet \
       --industry data/synthetic/raw/industry.csv --out data/synthetic/processed
C=configs/smoke.yaml
python scripts/run_rolling.py --config $C --out runs/smoke/factorgcl
python scripts/run_rolling.py --config $C --out runs/smoke/gru       --set model.model_type=gru
python scripts/run_rolling.py --config $C --out runs/smoke/wo_hidden --set model.use_hidden=false
python scripts/run_rolling.py --config $C --out runs/smoke/wo_cl     --set model.use_cl=false
python scripts/run_backtest.py --config $C --out reports/smoke \
       --runs runs/smoke/factorgcl runs/smoke/gru runs/smoke/wo_hidden runs/smoke/wo_cl
