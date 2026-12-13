"""CPU self-check for TEST.EVAL_FEAT, MODEL.HEADS.VIEW_BN and MODEL.LOSSES.TRI.CROSS_VIEW.
Run from the repo root:  python tests/test_readout_options.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastreid.config import get_cfg
from fastreid.modeling.heads.embedding_head import EmbeddingHead
from fastreid.modeling.losses.triplet_loss import hard_example_mining, triplet_loss


def head(opts):
    cfg = get_cfg()
    cfg.merge_from_file('configs/CARGO/visa_fix.yml')
    cfg.merge_from_list(['MODEL.HEADS.NUM_CLASSES', '10'] + opts)
    return EmbeddingHead(cfg)


def test_eval_feat():
    torch.manual_seed(0)
    x = torch.randn(6, 768, 1, 1)
    h = head([])
    h.bottleneck[0].running_mean.normal_()
    h.eval()
    with torch.no_grad():
        after = h(x)
        h.eval_feat = 'before'
        before = h(x)
    assert torch.equal(before, x[..., 0, 0]), "'before' must return the pooled feature unchanged"
    assert not torch.allclose(after, before), "'after' must go through the BNNeck"


def test_view_bn():
    torch.manual_seed(0)
    x, views = torch.randn(8, 768, 1, 1), torch.tensor([0, 1, 1, 0, 1, 0, 0, 1])
    h = head(['MODEL.HEADS.VIEW_BN', 'True'])
    g0, a0 = h.bottleneck_ground.running_mean.clone(), h.bottleneck[0].running_mean.clone()
    h.train()
    h(x, torch.arange(8) % 10, views=views)
    assert not torch.equal(h.bottleneck_ground.running_mean, g0), 'ground BN must see the ground images'
    assert not torch.equal(h.bottleneck[0].running_mean, a0), 'aerial BN must see the aerial images'
    h.eval()
    with torch.no_grad():
        mixed = h(x, views=views)
        alone = torch.cat([h(x[i:i + 1], views=views[i:i + 1]) for i in range(8)])
    assert torch.allclose(mixed, alone, atol=1e-5), 'each image must use the BN of its own view'
    assert 'bottleneck_ground.weight' not in head([]).state_dict(), 'flag off must keep the checkpoint layout'


def test_cross_view_triplet():
    torch.manual_seed(0)
    emb, ids = torch.randn(8, 16), torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    plain = triplet_loss(emb, ids, 0.0, False, True)
    same_view = triplet_loss(emb, ids, 0.0, False, True, views=torch.zeros(8, dtype=torch.long))
    assert torch.allclose(plain, same_view), 'no cross-view positive -> keep all positives (same loss)'

    dist = torch.rand(8, 8)
    is_pos = ids.view(8, 1).eq(ids.view(1, 8)).float()
    old_an, _ = torch.min(dist * (1 - is_pos) + is_pos * 1e9, dim=1)  # mining before the mask change
    _, new_an = hard_example_mining(dist, is_pos, 1 - is_pos)
    assert torch.equal(old_an, new_an), 'complementary masks must give the old hardest negatives'

    views = torch.tensor([0, 1, 0, 1, 0, 1, 0, 0])  # id 3 has no ground sample -> keeps its positives
    cross = triplet_loss(emb, ids, 0.0, False, True, views=views)
    assert torch.isfinite(cross), 'cross-view loss must stay finite'


if __name__ == '__main__':
    test_eval_feat()
    test_view_bn()
    test_cross_view_triplet()
    print('all readout / view-BN / cross-view checks passed')
