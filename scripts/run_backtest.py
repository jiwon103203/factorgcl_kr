"""Backtest one or more rolling runs on the configured universes (KOSPI large-cap / KOSDAQ top).

  python scripts/run_backtest.py --config configs/default.yaml \
      --runs runs/factorgcl runs/gru runs/wo_hidden --out reports/main
Outputs: summary.csv (metrics per run x universe), ic_by_universe.csv, daily_<universe>.csv,
yearly_<run>_<universe>.csv and cum_excess.png (needs matplotlib).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from factorgcl.backtest import performance, run_backtest, universe_mask, yearly_table
from factorgcl.config import load_config
from factorgcl.data.panel import Panel
from factorgcl.evaluate import summarize_ic

# categorical slots in fixed order (validated: adjacent CVD ΔE >= 11.8 on white)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def score_matrix(panel: Panel, preds: pd.DataFrame, col: str) -> np.ndarray:
    S = np.full(panel.shape, np.nan)
    col_of = {c: j for j, c in enumerate(panel.codes)}
    rows = np.searchsorted(panel.dates, preds["date"].values.astype("datetime64[D]"))
    cols = preds["code"].map(col_of)
    ok = cols.notna().values
    S[rows[ok], cols[ok].astype(int).values] = preds[col].values[ok]
    return S


def plot(curves: dict[str, pd.DataFrame], universes: list[str], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the chart (the daily_*.csv files hold the same curves)")
        return
    grid, text2 = "#e6e6e6", "#6b6b6b"
    fig, axes = plt.subplots(len(universes), 1, figsize=(10, 3.6 * len(universes)), squeeze=False)
    for ax, uni in zip(axes[:, 0], universes):
        ax.axhline(0, color=text2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        for k, (run, df) in enumerate(curves[uni].items()):
            ax.plot(df.index, df.values * 100, lw=2, color=SERIES[k % len(SERIES)], label=run,
                    solid_capstyle="round", solid_joinstyle="round", zorder=2)
        ax.set_title(f"{uni}: cumulative excess return vs equal-weighted universe (after costs)", loc="left", fontsize=11)
        ax.set_ylabel("%")
        ax.grid(axis="y", color=grid, lw=1, ls="-")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=text2)
        ax.legend(frameon=False, fontsize=9, ncol=min(4, len(curves[uni])))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    bc = cfg.backtest
    if bc.hold not in cfg.data.horizons:
        raise ValueError(f"backtest.hold={bc.hold} must be one of data.horizons {cfg.data.horizons}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    panel = Panel.load(cfg.data.processed_dir)
    masks = {name: universe_mask(panel, spec, bc.size_metric, bc.size_window) for name, spec in bc.universes.items()}

    summary, ic_rows = [], []
    curves = {u: {} for u in masks}
    daily = {u: {} for u in masks}
    for run in a.runs:
        name = Path(run).name
        preds = pd.read_parquet(Path(run) / "preds_all.parquet")
        S = score_matrix(panel, preds, f"pred_{bc.hold}")
        rows = np.searchsorted(panel.dates, preds["date"].values.astype("datetime64[D]"))
        col_of = {c: j for j, c in enumerate(panel.codes)}
        cols = preds["code"].map(col_of).astype(int).values
        for uni, mask in masks.items():
            in_uni = mask[rows, cols]
            ic = summarize_ic(preds[in_uni], cfg.data.horizons)
            ic_rows.append(ic.assign(run=name, universe=uni).reset_index())
            bt = run_backtest(panel, S, mask, bc)
            perf = performance(bt)
            summary.append({"run": name, "universe": uni, f"IC(Δt={bc.hold})": ic.loc[bc.hold, "IC"],
                            f"ICIR(Δt={bc.hold})": ic.loc[bc.hold, "ICIR"], **perf})
            yearly_table(bt).to_csv(out / f"yearly_{name}_{uni}.csv")
            curves[uni][name] = bt["cum_excess"]
            daily[uni][name] = bt[["port_ret", "bench_ret", "excess", "cum_excess", "turnover"]]
    for uni in masks:
        pd.concat(daily[uni], axis=1).to_csv(out / f"daily_{uni}.csv")
    res = pd.DataFrame(summary)
    res.to_csv(out / "summary.csv", index=False)
    pd.concat(ic_rows, ignore_index=True).to_csv(out / "ic_by_universe.csv", index=False)
    plot(curves, list(masks), out / "cum_excess.png")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
