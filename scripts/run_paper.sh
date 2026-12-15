#!/usr/bin/env bash
# Full experiment on real KOSPI+KOSDAQ data (GPU recommended).
#   RAW=data/raw ./scripts/run_paper.sh            # expects $RAW/prices.parquet and $RAW/industry.csv
#   (DataGuide export: python scripts/dataguide_to_long.py --src export.xlsx --out $RAW/prices.parquet)
#   UNIVERSE=data/raw/universe.csv ...              # optional index-membership snapshots
#   STAGES="main baseline ablation msens variants backtest"  # subset of stages to run
#   variants: FactorGCL with rank labels, and with WICS mid-level classes ($RAW/industry_wics_m.csv)
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=${RAW:-data/raw}
C=${CONFIG:-configs/default.yaml}
STAGES=${STAGES:-"prepare main baseline ablation backtest"}
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has prepare; then
  if [[ ! -f "$RAW/industry.csv" ]]; then
    echo "ERROR: $RAW/industry.csv not found. FactorGCL needs an industry classification for its prior factors"
    echo "       (see README: 업종 파일). Run scripts/prepare_data.py without --industry only for data checks."
    exit 1
  fi
  python scripts/prepare_data.py --prices "$RAW/prices.parquet" --industry "$RAW/industry.csv" \
         ${UNIVERSE:+--universe "$UNIVERSE"} --out data/processed --start 2013-01-01
fi
# --resume lets an interrupted run continue from the last finished yearly window
has main     && python scripts/run_rolling.py --config $C --out runs/factorgcl --resume
has baseline && python scripts/run_rolling.py --config $C --out runs/gru --resume --set model.model_type=gru
if has ablation; then                                      # paper Table 2
  python scripts/run_rolling.py --config $C --out runs/wo_prior    --resume --set model.use_prior=false
  python scripts/run_rolling.py --config $C --out runs/wo_hidden   --resume --set model.use_hidden=false
  python scripts/run_rolling.py --config $C --out runs/wo_alpha_cl --resume --set model.use_alpha=false model.use_cl=false
  python scripts/run_rolling.py --config $C --out runs/wo_cl       --resume --set model.use_cl=false
fi
if has msens; then                                         # paper Fig. 6
  for M in 4 8 16 64 128; do
    python scripts/run_rolling.py --config $C --out runs/m$M --resume --set model.n_hidden_factors=$M
  done
fi
if has variants; then
  python scripts/run_rolling.py --config $C --out runs/factorgcl_rank --resume --set data.label_norm=rank
  if [[ -f "$RAW/industry_wics_m.csv" ]]; then
    python scripts/prepare_data.py --prices "$RAW/prices.parquet" --industry "$RAW/industry_wics_m.csv" \
           ${UNIVERSE:+--universe "$UNIVERSE"} --out data/processed_wics_m --start 2013-01-01
    python scripts/run_rolling.py --config $C --out runs/factorgcl_wics_m --resume --set data.processed_dir=data/processed_wics_m
  fi
fi
if has backtest; then
  runs=(); for r in runs/factorgcl runs/gru runs/wo_prior runs/wo_hidden runs/wo_alpha_cl runs/wo_cl \
                    runs/factorgcl_rank runs/factorgcl_wics_m; do
    [[ -f $r/preds_all.parquet ]] && runs+=("$r"); done
  python scripts/run_backtest.py --config $C --out reports/main --runs "${runs[@]}"
fi
