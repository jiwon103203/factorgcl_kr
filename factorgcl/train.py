"""Training / inference for one rolling window."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data.dataset import N_FEATURES, CrossSectionData
from .evaluate import pearson_cols
from .model.factorgcl import build_model
from .rolling import Window


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_mse(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m = torch.isfinite(y)
    if not bool(m.any()):
        return y_hat.sum() * 0.0
    return ((y_hat[m] - y[m]) ** 2).mean()                     # Eq.(12) over the valid (i, l) pairs


@torch.no_grad()
def evaluate_days(model, data: CrossSectionData, days) -> float:
    """Mean (over days and horizons) Pearson IC; used for early stopping."""
    model.eval()
    ics = []
    for t in days:
        if data.n_eligible(int(t)) < data.cfg.min_stocks:
            continue
        b = data.day(int(t))
        y_hat, _ = model(b["x"], b["beta"])
        ics.append(pearson_cols(y_hat, b["y_eval"]).cpu().numpy())
    if not ics:
        return float("nan")
    return float(np.nanmean(np.stack(ics)))


def train_window(cfg: Config, data: CrossSectionData, window: Window, log=print):
    tc, mc = cfg.train, cfg.model
    set_seed(tc.seed)
    data.fit_normalizer(window.train_days, seed=tc.seed)
    model = build_model(mc, N_FEATURES, data.K, len(cfg.data.horizons)).to(data.device)
    opt = torch.optim.Adam(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    use_cl = mc.model_type == "factorgcl" and mc.use_cl

    train_days = np.array([t for t in window.train_days if data.n_eligible(int(t)) >= cfg.data.min_stocks])
    rng = np.random.default_rng(tc.seed)
    best_ic, best_state, best_epoch, bad = -np.inf, None, -1, 0
    history = []
    for epoch in range(tc.epochs):
        model.train()
        t0 = time.time()
        days = rng.permutation(train_days)
        if tc.max_train_days and len(days) > tc.max_train_days:
            days = days[: tc.max_train_days]
        mse_sum, cl_sum, n_cl = 0.0, 0.0, 0
        for t in days:
            b = data.day(int(t), with_future=use_cl)
            y_hat, cl = model(b["x"], b["beta"], b.get("xf"), b.get("cl_mask"))
            mse = masked_mse(y_hat, b["y"])
            loss = mse if cl is None else mse + tc.gamma * cl     # Eq.(13)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tc.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()
            mse_sum += mse.item()
            if cl is not None:
                cl_sum += cl.item()
                n_cl += 1
        valid_ic = evaluate_days(model, data, window.valid_days)
        rec = {"epoch": epoch, "mse": mse_sum / max(len(days), 1), "cl": cl_sum / n_cl if n_cl else None,
               "valid_ic": valid_ic, "sec": round(time.time() - t0, 1)}
        history.append(rec)
        log(f"  epoch {epoch:3d}  mse {rec['mse']:.4f}  cl {rec['cl'] if rec['cl'] is None else round(rec['cl'], 4)}"
            f"  valid IC {valid_ic:.4f}  ({rec['sec']}s)")
        if np.isfinite(valid_ic) and valid_ic > best_ic:
            best_ic, best_state, best_epoch, bad = valid_ic, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= tc.early_stop:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_valid_ic": best_ic, "history": history}


@torch.no_grad()
def predict_days(model, data: CrossSectionData, days) -> pd.DataFrame:
    model.eval()
    hs = data.horizons
    frames = []
    for t in days:
        t = int(t)
        if data.n_eligible(t) < data.cfg.min_stocks:
            continue
        b = data.day(t)
        y_hat, _ = model(b["x"], b["beta"])
        cols = {"date": np.repeat(data.panel.dates[t], len(b["idx"])), "code": data.panel.codes[b["idx"].cpu().numpy()]}
        yh, y, yr = y_hat.cpu().numpy(), b["y_eval"].cpu().numpy(), b["y_raw"].cpu().numpy()
        for j, h in enumerate(hs):
            cols[f"pred_{h}"] = yh[:, j]
            cols[f"label_{h}"] = y[:, j]
            cols[f"ret_{h}"] = yr[:, j]
        frames.append(pd.DataFrame(cols))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def save_window(out_dir: Path, model, data: CrossSectionData, info: dict, preds: pd.DataFrame, cfg: Config) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "norm_center": data.norm_center.cpu(), "norm_scale": data.norm_scale.cpu(),
        "config": cfg.to_dict(), "industry_names": data.panel.industry_names,
    }, out_dir / "model.pt")
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    preds.to_parquet(out_dir / "preds.parquet", index=False)
