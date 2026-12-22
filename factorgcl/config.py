"""Experiment configuration (YAML <-> dataclasses)."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    processed_dir: str = "data/processed"
    lookback: int = 60            # T: length of historical window x
    future_len: int = 20          # T': length of future window x' (contrastive learning only)
    horizons: list[int] = field(default_factory=lambda: [1, 5, 10, 20])  # Δt of the multi-label heads
    min_traded_ratio: float = 0.9  # a stock needs >= this share of traded days inside the lookback window
    label_winsor: float = 0.01    # per-day winsorisation quantile before cross-sectional z-scoring of labels
    # training target: "zscore" (paper: cross-sectionally standardised returns) or "rank" (cross-sectional
    # rank scaled to unit variance, robust to fat tails).  Evaluation always uses the z-scored labels.
    label_norm: str = "zscore"
    feature_clip: float = 3.0     # robust z-score clip for input features
    norm_fit_days: int = 250      # number of training days sampled to fit the feature normaliser
    min_stocks: int = 50          # skip days whose cross-section is smaller than this
    # market-cap limits on the training / prediction cross-section, in 억원 (the mktcap column is in 원);
    # judged on the trailing `mktcap_window`-day mean up to t.  0 = no bound.
    min_mktcap: float = 0
    max_mktcap: float = 0
    # keep only the N largest KOSPI + KOSDAQ stocks (combined) by the same trailing mean, ranked among the
    # listed stocks inside the 억원 limits, as the backtest universe {market: ALL, size: N}.  0 = no limit.
    top_n_mktcap: int = 0
    mktcap_window: int = 20


@dataclass
class ModelConfig:
    model_type: str = "factorgcl"  # "factorgcl" | "gru"
    hidden: int = 64               # H
    gru_layers: int = 2
    dropout: float = 0.0
    n_hidden_factors: int = 32     # M (paper Fig. 6: best around 32)
    use_prior: bool = True         # ablation "-wo Prior"
    use_hidden: bool = True        # ablation "-wo Hidden"
    use_alpha: bool = True         # ablation "-wo Alpha&CL" (turns CL off as well)
    use_cl: bool = True            # ablation "-wo CL"
    proj_dim: int = 64             # output size of the projection head p(.)
    tau: float = 0.1               # InfoNCE temperature
    leaky_slope: float = 0.01
    # Eq.(10) defines the future alpha as the raw residual e'_s - e'_p - e'_h.  Set True to also pass it
    # through the (shared) individual-alpha layer of Eq.(7) so both sides of the contrast are symmetric.
    cl_future_alpha_module: bool = False


@dataclass
class TrainConfig:
    lr: float = 2e-4
    weight_decay: float = 0.0
    epochs: int = 50
    early_stop: int = 10           # patience in epochs on the validation IC
    gamma: float = 0.1             # weight of the contrastive loss, Eq.(13)
    grad_clip: float = 3.0
    seed: int = 0
    device: str = "auto"           # "auto" | "cpu" | "cuda" | "cuda:0" ...
    max_train_days: int = 0        # >0: subsample this many training days per epoch (speed knob)


@dataclass
class RollingConfig:
    test_start: str = "2020-01-01"
    test_end: str = "2026-12-31"
    train_months: int = 60         # paper: 5 years
    valid_months: int = 12         # paper: 1 year
    test_months: int = 12          # retrain every year


@dataclass
class UniverseSpec:
    market: str = "KOSPI"          # KOSPI | KOSDAQ | ALL
    size: int = 200                # top-N by size metric (ignored when a membership file provides it)
    membership: str = ""           # name of a universe column from the optional universe file
    min_mktcap: float = 0          # 억원, 0 = no bound; applied before the top-N cut (and to membership)
    max_mktcap: float = 0          # 억원, 0 = no bound


@dataclass
class BacktestConfig:
    topk: int = 30
    hold: int = 10                 # Δt; prediction head used = the one whose horizon equals `hold`
    buy_cost: float = 0.001
    sell_cost: float = 0.002       # paper: 0.3% in total; sell side carries the transaction tax in Korea
    size_metric: str = "auto"      # "mktcap" | "value" | "auto" (mktcap if available)
    size_window: int = 20          # trailing days used to average the size metric
    limit_threshold: float = 0.295  # |ret| >= this with high == low  -> locked limit move (cannot trade)
    universes: dict[str, UniverseSpec] = field(default_factory=lambda: {
        "kospi_large200": UniverseSpec(market="KOSPI", size=200),
        "kosdaq_top150": UniverseSpec(market="KOSDAQ", size=150),
    })


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    rolling: RollingConfig = field(default_factory=RollingConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, raw):
    if raw is None:
        return cls()
    obj = cls()
    for f in fields(cls):
        if f.name not in raw:
            continue
        val = raw[f.name]
        cur = getattr(obj, f.name)
        if is_dataclass(cur):
            val = _build(type(cur), val)
        elif f.name == "universes":
            val = {k: _build(UniverseSpec, v) for k, v in val.items()}
        setattr(obj, f.name, val)
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return obj


def _parse_scalar(text: str):
    return yaml.safe_load(text)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    raw = {}
    if path:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    raw = copy.deepcopy(raw)
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        node = raw
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_scalar(value)
    return _build(Config, raw)


def save_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, allow_unicode=True, sort_keys=False)
