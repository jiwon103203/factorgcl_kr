"""Building blocks: hypergraph convolution and the GRU feature extractor."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HyperGCN(nn.Module):
    """One hypergraph convolution, Eq.(1) of the paper (HGNN, Feng et al. 2019):

        e' = σ( Dn^{-1/2} H W De^{-1} H^T Dn^{-1/2} e w )

    H (N x E) is the (possibly soft, values in [0,1]) incidence matrix, W = I unless edge weights are given,
    Dn(v) = Σ_e W(e) H(v,e), De(e) = Σ_v H(v,e).  Nodes or hyperedges with zero degree get zero messages
    (e.g. a stock without an industry label receives no prior-factor information).
    Computed right-to-left in O(N·E·d) without forming the N x N propagation matrix.
    """

    def __init__(self, dim_in: int, dim_out: int, negative_slope: float = 0.01):
        super().__init__()
        self.weight = nn.Linear(dim_in, dim_out, bias=False)
        self.negative_slope = negative_slope

    @staticmethod
    def _safe_pow(d: torch.Tensor, p: float) -> torch.Tensor:
        return torch.where(d > 0, d.clamp_min(1e-12).pow(p), torch.zeros_like(d))

    def propagate(self, x: torch.Tensor, H: torch.Tensor, edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        if edge_weight is None:
            edge_weight = torch.ones(H.shape[1], device=H.device, dtype=H.dtype)
        dn = H @ edge_weight                       # (N,)
        de = H.sum(dim=0)                          # (E,)
        dn_is = self._safe_pow(dn, -0.5)
        de_inv = self._safe_pow(de, -1.0)
        m = self.weight(x) * dn_is[:, None]        # message extraction
        edge = (H.t() @ m) * (edge_weight * de_inv)[:, None]   # aggregation per hyperedge (factor)
        return (H @ edge) * dn_is[:, None]         # sharing back to the member stocks

    def forward(self, x, H, edge_weight=None):
        return F.leaky_relu(self.propagate(x, H, edge_weight), self.negative_slope)


class FeatureExtractor(nn.Module):
    """GRU over the T-day window; the last hidden state followed by BatchNorm is the stock embedding e_s.

    The paper only says "a gated recurrent unit with a batch normalization"; BatchNorm is applied to the
    GRU output here (a day's cross-section is one batch, so it normalises embeddings across stocks).
    """

    def __init__(self, d_feat: int, hidden: int, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(d_feat, hidden, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.bn = nn.BatchNorm1d(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (N, T, D) -> (N, H)
        out, _ = self.gru(x)
        return self.bn(out[:, -1, :])
