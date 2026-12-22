"""Per-day cross-sections for training / inference.

For trading day t the model sees every eligible stock i with
  x[i]     : (T, 6)  features of days t-T+1..t          (only information known at the close of t)
  beta[i]  : (K,)    one-hot industry exposure at t      (prior hyperedges)
  y[i, l]  : cross-sectionally standardised VWAP return  vwap[t+1+Δt_l] / vwap[t+1] - 1
  xf[i]    : (T', 6) features of days t+1..t+T'          (future window, used ONLY by the contrastive loss
                                                          during training)

Features (Alpha360-style, normalised per window):
  log(open|high|low|close|vwap of day k / close of the window's last day), and
  log1p(volume of day k) - mean_k log1p(volume)          (mean of logs is robust to zero-volume days)
followed by a robust z-score (median / MAD) fitted on the training days only, clipped to ±clip.

Eligible on day t: listed for the whole lookback, traded on t and on >= min_traded_ratio of the lookback days,
on KOSPI / KOSDAQ, and (optional) with a trailing mean market cap inside [min_mktcap, max_mktcap] 억원
and (optional) among the top_n_mktcap largest listed KOSPI + KOSDAQ stocks by that mean.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import DataConfig
from .panel import Panel, mktcap_band, mktcap_top_n

N_FEATURES = 6


def _window_count(mask: torch.Tensor, length: int) -> torch.Tensor:
    """count[t] = number of True in mask[t-length+1 .. t] (0 if the window starts before 0)."""
    c = torch.cumsum(mask.to(torch.int32), dim=0)
    out = torch.zeros_like(c)
    out[length:] = c[length:] - c[:-length]
    out[length - 1] = c[length - 1]
    return out


class CrossSectionData:
    def __init__(self, panel: Panel, cfg: DataConfig, device: torch.device | str = "cpu"):
        self.panel = panel
        self.cfg = cfg
        self.device = torch.device(device)
        T, N = panel.shape
        self.T, self.N = T, N
        self.K = panel.n_industries
        self.horizons = list(cfg.horizons)

        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.log(np.stack([panel.open, panel.high, panel.low, panel.close, panel.vwap], axis=-1))
        logp = np.where(np.isfinite(logp), logp, 0.0).astype(np.float32)
        self.logp = torch.from_numpy(logp).to(self.device)                      # (T, N, 5)
        self.log_close = self.logp[..., 3]
        self.vwap = torch.from_numpy(np.nan_to_num(panel.vwap, nan=0.0)).to(self.device)
        self.log_vol = torch.log1p(torch.from_numpy(panel.volume).to(self.device))
        self.listed = torch.from_numpy(panel.listed).to(self.device)
        self.traded = torch.from_numpy(panel.traded).to(self.device)
        self.industry = torch.from_numpy(panel.industry.astype(np.int64)).to(self.device)
        market = torch.from_numpy(panel.market.astype(np.int64)).to(self.device)

        L, F = cfg.lookback, cfg.future_len
        listed_cnt = _window_count(self.listed, L)
        traded_cnt = _window_count(self.traded, L)
        self.eligible = (
            (listed_cnt == L)
            & self.traded
            & (traded_cnt >= int(np.ceil(cfg.min_traded_ratio * L)))
            & ((market == 1) | (market == 2))
        )
        self.universe_note = ""
        top_n = int(cfg.top_n_mktcap or 0)
        if 0 < top_n < cfg.min_stocks:
            raise ValueError(f"top_n_mktcap={top_n} is below min_stocks={cfg.min_stocks}: every day would be skipped")
        band = mktcap_band(panel, cfg.min_mktcap, cfg.max_mktcap, cfg.mktcap_window)
        top = mktcap_top_n(panel, top_n, cfg.mktcap_window, band)
        if top is not None:
            band = top
        if band is not None:
            base = self.eligible
            self.eligible = base & torch.from_numpy(band).to(self.device)
            days = base.any(dim=1)
            before, after = (float(m[days].sum(dim=1).float().mean()) if bool(days.any()) else 0.0
                             for m in (base, self.eligible))
            parts = []
            if float(cfg.min_mktcap or 0) or float(cfg.max_mktcap or 0):
                lo, hi = (f"{float(v):g}" if float(v or 0) else "-" for v in (cfg.min_mktcap, cfg.max_mktcap))
                parts.append(f"{lo} ~ {hi} 억원")
            if top_n:
                parts.append(f"top {top_n} (KOSPI+KOSDAQ)")
            self.universe_note = (f"market-cap limit {', then '.join(parts)} ({cfg.mktcap_window}d mean): "
                                  f"{before:.0f} -> {after:.0f} stocks per day")
        # future window [t+1, t+F] must be fully listed and mostly traded (shift counts by F)
        f_listed = _window_count(self.listed, F)
        f_traded = _window_count(self.traded, F)
        fut_ok = torch.zeros_like(self.eligible)
        fut_ok[: T - F] = (f_listed[F:] == F) & (f_traded[F:] >= int(np.ceil(cfg.min_traded_ratio * F)))
        self.future_ok = fut_ok

        self.norm_center: torch.Tensor | None = None
        self.norm_scale: torch.Tensor | None = None

    # ------------------------------------------------------------------ features
    def raw_window(self, end_t: int, idx: torch.Tensor, length: int) -> torch.Tensor:
        """Un-normalised features of days end_t-length+1 .. end_t -> (n, length, 6)."""
        s = end_t - length + 1
        if s < 0:
            raise IndexError(f"window [{s}, {end_t}] starts before the panel")
        lp = self.logp[s: end_t + 1][:, idx]                                     # (len, n, 5)
        lp = lp - self.log_close[end_t, idx][None, :, None]
        lv = self.log_vol[s: end_t + 1][:, idx]                                  # (len, n)
        lv = lv - lv.mean(dim=0, keepdim=True)
        return torch.cat([lp, lv[..., None]], dim=-1).permute(1, 0, 2).contiguous()

    def fit_normalizer(self, days, seed: int = 0, rows_per_day: int = 20000) -> None:
        rng = np.random.default_rng(seed)
        days = np.asarray(days)
        days = days[[bool(self.eligible[t].any()) for t in days]]
        if len(days) > self.cfg.norm_fit_days:
            days = rng.choice(days, self.cfg.norm_fit_days, replace=False)
        chunks = []
        for t in days:
            idx = torch.nonzero(self.eligible[t]).squeeze(1)
            f = self.raw_window(int(t), idx, self.cfg.lookback).reshape(-1, N_FEATURES)
            if f.shape[0] > rows_per_day:
                f = f[torch.from_numpy(rng.choice(f.shape[0], rows_per_day, replace=False)).to(f.device)]
            chunks.append(f.cpu().numpy())
        if not chunks:
            raise ValueError("No eligible stocks in the training days: cannot fit the feature normaliser")
        allf = np.concatenate(chunks)
        center = np.median(allf, axis=0)
        mad = np.median(np.abs(allf - center), axis=0) * 1.4826
        mad = np.where(mad > 1e-8, mad, np.std(allf, axis=0) + 1e-8)
        self.norm_center = torch.tensor(center, dtype=torch.float32, device=self.device)
        self.norm_scale = torch.tensor(mad, dtype=torch.float32, device=self.device)

    def set_normalizer(self, center, scale) -> None:
        self.norm_center = torch.as_tensor(center, dtype=torch.float32, device=self.device)
        self.norm_scale = torch.as_tensor(scale, dtype=torch.float32, device=self.device)

    def normalize(self, f: torch.Tensor) -> torch.Tensor:
        if self.norm_center is None:
            raise RuntimeError("Call fit_normalizer() (on training days) before building inputs")
        z = (f - self.norm_center) / self.norm_scale
        c = self.cfg.feature_clip
        return torch.nan_to_num(z.clamp(-c, c), nan=0.0)

    # -------------------------------------------------------------------- labels
    def raw_labels(self, t: int, idx: torch.Tensor) -> torch.Tensor:
        """vwap[t+1+h] / vwap[t+1] - 1 for each horizon; NaN when a leg is missing or not traded."""
        n = idx.numel()
        out = torch.full((n, len(self.horizons)), float("nan"), device=self.device)
        e = t + 1
        if e >= self.T:
            return out
        p0 = self.vwap[e, idx]
        ok0 = self.traded[e, idx] & (p0 > 0)
        for j, h in enumerate(self.horizons):
            x = e + h
            if x >= self.T:
                continue
            p1 = self.vwap[x, idx]
            ok = ok0 & self.traded[x, idx] & (p1 > 0)
            out[ok, j] = p1[ok] / p0[ok] - 1.0
        return out

    @staticmethod
    def rank_labels(y: torch.Tensor) -> torch.Tensor:
        """Cross-sectional rank -> uniform(-0.5, 0.5) * sqrt(12): zero mean, unit variance (Qlib CSRankNorm)."""
        out = torch.full_like(y, float("nan"))
        for j in range(y.shape[1]):
            m = torch.isfinite(y[:, j])
            n = int(m.sum())
            if n < 3:
                continue
            r = torch.argsort(torch.argsort(y[m, j])).to(y.dtype)
            out[m, j] = ((r + 0.5) / n - 0.5) * (12 ** 0.5)
        return out

    def standardize_labels(self, y: torch.Tensor) -> torch.Tensor:
        q = self.cfg.label_winsor
        out = torch.full_like(y, float("nan"))
        for j in range(y.shape[1]):
            col = y[:, j]
            m = torch.isfinite(col)
            if int(m.sum()) < 3:
                continue
            v = col[m]
            if q > 0:
                lo, hi = torch.quantile(v, q), torch.quantile(v, 1 - q)
                v = v.clamp(lo, hi)
            out[m, j] = (v - v.mean()) / (v.std() + 1e-8)
        return out

    # ----------------------------------------------------------------- a day
    def n_eligible(self, t: int) -> int:
        return int(self.eligible[t].sum())

    def day(self, t: int, with_future: bool = False) -> dict:
        idx = torch.nonzero(self.eligible[t]).squeeze(1)
        x = self.normalize(self.raw_window(t, idx, self.cfg.lookback))
        ind = self.industry[t, idx]
        beta = torch.zeros(idx.numel(), max(self.K, 1), device=self.device)
        known = ind >= 0
        beta[known, ind[known]] = 1.0
        y_raw = self.raw_labels(t, idx)
        y_eval = self.standardize_labels(y_raw)
        y = self.rank_labels(y_raw) if self.cfg.label_norm == "rank" else y_eval
        out = {"t": t, "idx": idx, "x": x, "beta": beta, "y": y, "y_eval": y_eval, "y_raw": y_raw}
        if with_future:
            F = self.cfg.future_len
            mask = self.future_ok[t, idx]
            if t + F < self.T and bool(mask.any()):
                out["xf"] = self.normalize(self.raw_window(t + F, idx[mask], F))
                out["cl_mask"] = mask
        return out
