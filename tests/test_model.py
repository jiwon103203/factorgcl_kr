import pytest
import torch

from factorgcl.config import ModelConfig
from factorgcl.model.factorgcl import FactorGCL, build_model
from factorgcl.model.layers import HyperGCN


def dense_hypergcn(layer: HyperGCN, x, H, W=None):
    """Literal Eq.(1) with explicit matrices."""
    E = H.shape[1]
    W = torch.ones(E) if W is None else W
    dn = H @ W
    de = H.sum(0)
    dn_is = torch.diag(torch.where(dn > 0, dn.pow(-0.5), torch.zeros_like(dn)))
    de_inv = torch.diag(torch.where(de > 0, 1 / de, torch.zeros_like(de)))
    P = dn_is @ H @ torch.diag(W) @ de_inv @ H.t() @ dn_is
    return torch.nn.functional.leaky_relu(P @ layer.weight(x), layer.negative_slope)


def test_hypergcn_matches_dense_formula_soft_edges():
    torch.manual_seed(0)
    layer = HyperGCN(8, 5)
    x, H = torch.randn(20, 8), torch.rand(20, 6)
    W = torch.rand(6) + 0.5
    assert torch.allclose(layer(x, H, W), dense_hypergcn(layer, x, H, W), atol=1e-5)


def test_hypergcn_one_hot_is_industry_mean_and_zero_for_unlabelled():
    torch.manual_seed(1)
    layer = HyperGCN(4, 4, negative_slope=1.0)          # identity activation
    x = torch.randn(5, 4)
    ind = torch.tensor([0, 0, 1, 1, -1])
    H = torch.zeros(5, 2)
    H[torch.arange(4), ind[:4]] = 1.0
    out = layer(x, H)
    xw = layer.weight(x)
    assert torch.allclose(out[0], xw[:2].mean(0), atol=1e-6)
    assert torch.allclose(out[3], xw[2:4].mean(0), atol=1e-6)
    assert torch.all(out[4] == 0)


def _batch(n=40, T=60, Tf=20, K=5, D=6):
    torch.manual_seed(2)
    beta = torch.zeros(n, K)
    beta[torch.arange(n), torch.randint(0, K, (n,))] = 1
    mask = torch.ones(n, dtype=torch.bool)
    mask[:3] = False
    return torch.randn(n, T, D), beta, torch.randn(int(mask.sum()), Tf, D), mask


@pytest.mark.parametrize("flags", [
    {}, {"use_prior": False}, {"use_hidden": False}, {"use_cl": False}, {"use_alpha": False, "use_cl": False},
])
def test_factorgcl_variants_forward(flags):
    cfg = ModelConfig(hidden=16, n_hidden_factors=4, proj_dim=8, **flags)
    m = FactorGCL(cfg, 6, 5, 4)
    x, beta, xf, mask = _batch()
    m.train()
    y, cl = m(x, beta, xf, mask)
    assert y.shape == (40, 4)
    assert (cl is not None) == cfg.use_cl
    m.eval()
    y2, cl2 = m(x, beta, xf, mask)
    assert cl2 is None                                   # never uses future data at inference


def test_contrastive_gradients_reach_shared_modules():
    cfg = ModelConfig(hidden=16, n_hidden_factors=4, proj_dim=8)
    m = FactorGCL(cfg, 6, 5, 4).train()
    x, beta, xf, mask = _batch()
    _, cl = m(x, beta, xf, mask)
    cl.backward()
    for name, p in [("prototypes", m.prototypes), ("prior", m.prior.weight.weight),
                    ("hidden", m.hidden.weight.weight), ("future extractor", m.feat_future.gru.weight_ih_l0),
                    ("past extractor", m.feat.gru.weight_ih_l0)]:
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_cl_requires_alpha_and_gru_baseline():
    with pytest.raises(ValueError):
        FactorGCL(ModelConfig(use_alpha=False, use_cl=True), 6, 5, 4)
    g = build_model(ModelConfig(model_type="gru", hidden=8), 6, 5, 4)
    y, cl = g(torch.randn(10, 60, 6))
    assert y.shape == (10, 4) and cl is None
