"""Rolling training + out-of-sample prediction.

  python scripts/run_rolling.py --config configs/default.yaml --out runs/factorgcl
  python scripts/run_rolling.py --config configs/default.yaml --out runs/gru --set model.model_type=gru
  python scripts/run_rolling.py --config configs/default.yaml --out runs/wo_cl --set model.use_cl=false
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import _bootstrap  # noqa: F401
from factorgcl.config import load_config, save_config
from factorgcl.data.dataset import CrossSectionData
from factorgcl.data.panel import Panel
from factorgcl.evaluate import summarize_ic
from factorgcl.rolling import make_windows
from factorgcl.train import predict_days, resolve_device, save_window, train_window


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value", help="config overrides")
    ap.add_argument("--resume", action="store_true", help="skip windows that already have preds.parquet")
    ap.add_argument("--only", nargs="*", help="run only these windows (test start dates, e.g. 2020-01-01)")
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    log_fh = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    device = resolve_device(cfg.train.device)
    panel = Panel.load(cfg.data.processed_dir)
    data = CrossSectionData(panel, cfg.data, device)
    windows = make_windows(panel.dates, cfg.rolling, cfg.data)
    log(f"device={device}  panel={panel.shape}  industries={panel.n_industries}  model={cfg.model.model_type}  "
        f"args={' '.join(sys.argv[1:])}")
    if data.universe_note:
        log(data.universe_note)
    for w in windows:
        log(w.describe(panel.dates))
    if panel.n_industries == 0 and cfg.model.model_type == "factorgcl" and cfg.model.use_prior:
        log("WARNING: the panel has no industry classification: the prior-beta module receives no "
            "hyperedges (equivalent to -wo Prior). Prepare the data with --industry for the full model.")

    preds_all = []
    for w in windows:
        if a.only and w.name not in a.only:
            continue
        wdir = out / f"window_{w.name}"
        if a.resume and (wdir / "preds.parquet").exists():
            log(f"[{w.name}] exists, skipped")
            preds_all.append(pd.read_parquet(wdir / "preds.parquet"))
            continue
        t0 = time.time()
        log(f"[{w.name}] training ...")
        model, info = train_window(cfg, data, w, log=log)
        preds = predict_days(model, data, w.test_days)
        save_window(wdir, model, data, info, preds, cfg)
        ic = summarize_ic(preds, cfg.data.horizons)
        log(f"[{w.name}] best epoch {info['best_epoch']}  valid IC {info['best_valid_ic']:.4f}  "
            f"({time.time() - t0:.0f}s)\n{ic.round(4).to_string()}")
        preds_all.append(preds)

    if preds_all:
        allp = pd.concat(preds_all, ignore_index=True).sort_values(["date", "code"])
        allp.to_parquet(out / "preds_all.parquet", index=False)
        ic = summarize_ic(allp, cfg.data.horizons)
        ic.to_csv(out / "ic_summary.csv")
        log(f"== test period {allp['date'].min().date()} ~ {allp['date'].max().date()} ==\n{ic.round(4).to_string()}")
    log_fh.close()


if __name__ == "__main__":
    main()
