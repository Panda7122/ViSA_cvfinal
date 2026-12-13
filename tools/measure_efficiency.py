#!/usr/bin/env python
"""Params / GFLOPs / inference latency of a trained ViSA model (eval mode, fp32, like fastreid's evaluator).

Usage: python tools/measure_efficiency.py --config-file configs/CARGO/visa.yml --weights logs/.../model_best.pth
"""
import argparse
import sys
import time

import torch
from fvcore.nn import FlopCountAnalysis

sys.path.append('.')
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.utils.checkpoint import Checkpointer


def sdpa_flop(inputs, outputs):
    # fvcore has no handle for SDPA: count QK^T and AV as MACs (fvcore's "flop" = 1 MAC)
    q, k = inputs[0].type().sizes(), inputs[1].type().sizes()  # [..., N, d], [..., M, d]
    batch = 1
    for s in q[:-2]:
        batch *= s
    return 2 * batch * q[-2] * k[-2] * q[-1]


class Wrap(torch.nn.Module):
    """Tensor-in wrapper so fvcore can trace; half aerial / half ground queries."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        b = images.shape[0]
        views = ['Aerial' if i % 2 == 0 else 'Ground' for i in range(b)]
        camids = torch.zeros(b, dtype=torch.long, device=images.device)
        return self.model({'images': images.clone(), 'camids': camids, 'viewids': views})


@torch.no_grad()
def latency(model, x, warmup=30, iters=100):
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        model(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000  # ms per forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config-file', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--batch', type=int, default=128, help='throughput batch (eval IMS_PER_BATCH)')
    ap.add_argument('--bf16', action='store_true', help='latency under bf16 autocast')
    ap.add_argument('--top-k', type=int, default=0, help='override MoE top-k at inference (0 = config)')
    args = ap.parse_args()

    sd = torch.load(args.weights, map_location='cpu', weights_only=False)['model']
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.HEADS.NUM_CLASSES = sd['heads.weight'].shape[0]
    if args.top_k:
        cfg.MODEL.BACKBONE.TOP_K = args.top_k
    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(args.weights)
    model.eval()
    net = Wrap(model).cuda().eval()

    total = sum(p.numel() for p in model.parameters())
    # classifier weights are only used by the training losses
    clf = sum(p.numel() for n, p in model.named_parameters() if n in ('heads.weight', 'local_heads.weight', 'view_heads.weight'))

    h, w = cfg.INPUT.SIZE_TEST
    x1 = torch.randn(1, 3, h, w, device='cuda') * 50 + 120
    with torch.no_grad():
        fca = FlopCountAnalysis(net, (x1,)).set_op_handle('aten::scaled_dot_product_attention', sdpa_flop)
        fca.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        gflops = fca.total() / 1e9
        unsupported = dict(fca.unsupported_ops())

    xb = torch.randn(args.batch, 3, h, w, device='cuda') * 50 + 120
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16):
        ms1 = latency(net, x1)
        msb = latency(net, xb, warmup=10, iters=30)

    print(f'config       : {args.config_file}  bf16={args.bf16} top_k={cfg.MODEL.BACKBONE.TOP_K}')
    print(f'GPU          : {torch.cuda.get_device_name()}')
    print(f'Params total : {total / 1e6:.2f} M')
    print(f'Params infer : {(total - clf) / 1e6:.2f} M  (without classifier weights)')
    print(f'GFLOPs       : {gflops:.2f}  (fvcore, 1 MAC = 1 FLOP, batch 1, {h}x{w})')
    print(f'Latency bs1  : {ms1:.2f} ms / image')
    print(f'Latency bs{args.batch}: {msb / args.batch:.3f} ms / image  ({args.batch * 1000 / msb:.0f} img/s)')
    print(f'Uncounted ops: {unsupported}')


if __name__ == '__main__':
    main()
