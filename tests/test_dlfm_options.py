"""CPU self-check for the DLFM options (USE_VIEW_GCN / GCN_GRAD / PER_QUERY_TOPK / LEARN_EDGE).
Run from the repo root:  python tests/test_dlfm_options.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastreid.config import get_cfg
from fastreid.modeling.backbones.vision_transformer_multiview_ViSA import GraphConvolution, Vision_Transformer_ViSA


def test_forward_query():
    torch.manual_seed(0)
    B, P, K, D = 2, 4, 8, 32
    gcn = GraphConvolution(D)
    q, nbr = torch.randn(B, P, D), torch.randn(B, K, D)
    shared = gcn.forward_query(q, nbr)
    per_query = gcn.forward_query(q, nbr.unsqueeze(1).expand(-1, P, -1, -1))
    assert torch.allclose(shared, per_query, atol=1e-5), 'per-query path must match shared path'

    q1, n1 = q.clone().requires_grad_(), nbr.clone().requires_grad_()
    gcn.forward_query(q1, n1, grad=False).sum().backward()
    assert q1.grad is None and n1.grad is None, 'grad=False must not reach query / nbr'
    q2, n2 = q.clone().requires_grad_(), nbr.clone().requires_grad_()
    gcn.forward_query(q2, n2, grad=True).sum().backward()
    assert q2.grad.abs().sum() > 0 and n2.grad.abs().sum() > 0, 'grad=True must reach query / nbr'


def test_learn_edge():
    torch.manual_seed(0)
    B, P, K, D = 2, 4, 8, 32
    gcn = GraphConvolution(D, learn_edge=True, edge_dim=16)
    torch.nn.init.normal_(gcn.edge_k.weight, std=0.1)  # non-zero so the learned term matters
    q, nbr = torch.randn(B, P, D), torch.randn(B, K, D)
    shared = gcn.forward_query(q, nbr, grad=True)
    per_query = gcn.forward_query(q, nbr.unsqueeze(1).expand(-1, P, -1, -1), grad=True)
    assert torch.allclose(shared, per_query, atol=1e-5), 'learned edges: per-query must match shared'

    # zero-init edge_k: start from the original edges, row-normalised
    g0 = GraphConvolution(D, learn_edge=True, edge_dim=16)
    ref = GraphConvolution(D)
    ref.gcn_weights.data.copy_(g0.gcn_weights.data)
    q1 = q.clone().requires_grad_()
    out = g0.forward_query(q1, nbr, grad=True)
    out.sum().backward()
    assert torch.isfinite(out).all() and g0.edge_k.weight.grad.abs().sum() > 0, 'edge_k must get gradient'
    assert q1.grad.abs().sum() > 0
    assert not torch.allclose(out, ref.forward_query(q, nbr)), 'renormalised edges differ from raw ones'


def build(flags):
    cfg = get_cfg()
    cfg.merge_from_file('configs/CARGO/visa.yml')
    cfg.MODEL.BACKBONE.PRETRAIN = False
    for k, v in flags.items():
        cfg.MODEL.BACKBONE[k] = v
    torch.manual_seed(0)
    return Vision_Transformer_ViSA(cfg)


def test_full_model():
    x = torch.randn(4, 3, 256, 128)
    cam, view = torch.tensor([0, 1, 2, 3]), torch.tensor([0, 0, 1, 1])
    base = build({}).eval()
    fixed = build(dict(USE_VIEW_GCN=True, GCN_GRAD=True, PER_QUERY_TOPK=True)).eval()
    fixed.load_state_dict(base.state_dict())
    for m in (base, fixed):
        out = m(x, cam, view)
        assert out[1].shape == (4, 768, 1, 1) and torch.isfinite(out[1]).all()
    # with all fixes on, the GCN branch must send gradient into view_gcn
    fixed.train()
    fixed(x, cam, view)[1].sum().backward()
    assert fixed.view_gcn.gcn_weights.grad is not None, 'view_gcn must be used'
    assert not any('edge_' in k for k in base.state_dict()), 'flags off must not add parameters'

    learned = build(dict(USE_VIEW_GCN=True, GCN_GRAD=True, PER_QUERY_TOPK=True, LEARN_EDGE=True)).train()
    learned(x, cam, view)[1].sum().backward()
    assert learned.view_gcn.edge_k.weight.grad is not None and learned.share_gcn.edge_k.weight.grad is not None


if __name__ == '__main__':
    test_forward_query()
    test_learn_edge()
    test_full_model()
    print('all DLFM option checks passed')
