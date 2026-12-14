"""FactorGCL (Duan, Wang & Li, AAAI 2025) and a GRU baseline."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .layers import FeatureExtractor, HyperGCN


def info_nce(a: torch.Tensor, b: torch.Tensor, tau: float) -> torch.Tensor:
    """Eq.(11): row i of `a` must pick its own row of `b` among all N rows (cosine similarity / τ)."""
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    logits = a @ b.t() / tau
    target = torch.arange(a.shape[0], device=a.device)
    return F.cross_entropy(logits, target)


class FactorGCL(nn.Module):
    """Cascading residual hypergraph factor model.

    e_s  = φ_feat(x)                                   stock embedding (GRU + BN)
    e_p  = HyperGCN(e_s, β)                            prior beta: industries as hyperedges, Eq.(5)
    β_h  = sigmoid(e_r · c^T),  e_r = e_s - e_p        hidden factor exposures from M prototypes
    e_h  = HyperGCN(e_r, β_h)                          hidden beta, Eq.(6)
    e_α  = LeakyReLU(w_α (e_s - e_p - e_h) + b_α)      individual alpha, Eq.(7)
    ŷ(l) = w_o1(l) e_p + w_o2(l) e_h + w_o3(l) e_α + b(l)   one output per horizon, Eq.(8)

    Temporal residual contrastive learning, Eqs.(9)-(11): the future window x' is encoded by a separate
    extractor φ'_feat; the prior / hidden HyperGCNs are shared and reuse β and β_h from the past window.
    """

    def __init__(self, cfg: ModelConfig, d_feat: int, n_prior: int, n_out: int):
        super().__init__()
        self.cfg = cfg
        H, s = cfg.hidden, cfg.leaky_slope
        if cfg.use_cl and not cfg.use_alpha:
            raise ValueError("Contrastive learning needs the individual alpha module (use_alpha=True)")
        self.feat = FeatureExtractor(d_feat, H, cfg.gru_layers, cfg.dropout)
        self.prior = HyperGCN(H, H, s) if cfg.use_prior else None
        if cfg.use_hidden:
            self.prototypes = nn.Parameter(torch.randn(cfg.n_hidden_factors, H) / math.sqrt(H))
            self.hidden = HyperGCN(H, H, s)
        self.alpha = nn.Sequential(nn.Linear(H, H), nn.LeakyReLU(s)) if cfg.use_alpha else None
        self.head_p = nn.Linear(H, n_out, bias=False)
        self.head_h = nn.Linear(H, n_out, bias=False)
        self.head_a = nn.Linear(H, n_out, bias=True)
        if cfg.use_cl:
            self.feat_future = FeatureExtractor(d_feat, H, cfg.gru_layers, cfg.dropout)
            self.proj = nn.Sequential(nn.Linear(H, H), nn.LeakyReLU(s), nn.Linear(H, cfg.proj_dim))

    # ------------------------------------------------------------------ pieces
    def _prior(self, es, beta):
        return self.prior(es, beta) if self.prior is not None else torch.zeros_like(es)

    def hidden_exposure(self, er: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(er @ self.prototypes.t())          # (N, M), soft hyperedges in [0, 1]

    def encode(self, x: torch.Tensor, beta: torch.Tensor) -> dict:
        es = self.feat(x)
        ep = self._prior(es, beta)
        er = es - ep
        if self.cfg.use_hidden:
            bh = self.hidden_exposure(er)
            eh = self.hidden(er, bh)
        else:
            bh, eh = None, torch.zeros_like(es)
        res = er - eh
        ea = self.alpha(res) if self.alpha is not None else torch.zeros_like(es)
        return {"es": es, "ep": ep, "eh": eh, "ea": ea, "beta_h": bh}

    def predict(self, enc: dict) -> torch.Tensor:
        return self.head_p(enc["ep"]) + self.head_h(enc["eh"]) + self.head_a(enc["ea"])

    def contrastive(self, enc: dict, beta: torch.Tensor, xf: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        es_f = self.feat_future(xf)                              # Eq.(9)
        b = beta[mask]
        ep_f = self._prior(es_f, b)
        er_f = es_f - ep_f
        if self.cfg.use_hidden:
            eh_f = self.hidden(er_f, enc["beta_h"][mask])        # β_h from the historical window
        else:
            eh_f = torch.zeros_like(es_f)
        ea_f = er_f - eh_f                                       # Eq.(10)
        if self.cfg.cl_future_alpha_module:
            ea_f = self.alpha(ea_f)
        return info_nce(self.proj(enc["ea"][mask]), self.proj(ea_f), self.cfg.tau)

    # ----------------------------------------------------------------- forward
    def forward(self, x, beta, xf=None, cl_mask=None):
        enc = self.encode(x, beta)
        y_hat = self.predict(enc)
        cl = None
        if self.cfg.use_cl and self.training and xf is not None and cl_mask is not None and int(cl_mask.sum()) >= 2:
            cl = self.contrastive(enc, beta, xf, cl_mask)
        return y_hat, cl


class GRUModel(nn.Module):
    """Baseline: the same GRU + BN extractor with a linear multi-horizon head (no factors, no CL)."""

    def __init__(self, cfg: ModelConfig, d_feat: int, n_prior: int, n_out: int):
        super().__init__()
        self.cfg = cfg
        self.feat = FeatureExtractor(d_feat, cfg.hidden, cfg.gru_layers, cfg.dropout)
        self.head = nn.Linear(cfg.hidden, n_out)

    def forward(self, x, beta=None, xf=None, cl_mask=None):
        return self.head(self.feat(x)), None


def build_model(cfg: ModelConfig, d_feat: int, n_prior: int, n_out: int) -> nn.Module:
    if cfg.model_type == "factorgcl":
        return FactorGCL(cfg, d_feat, n_prior, n_out)
    if cfg.model_type == "gru":
        return GRUModel(cfg, d_feat, n_prior, n_out)
    raise ValueError(f"unknown model_type {cfg.model_type!r}")
