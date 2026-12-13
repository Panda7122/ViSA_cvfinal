#!/usr/bin/env python
"""Re-evaluate a trained ViSA checkpoint with test-time variants (no retraining).

variants: plain | flip | aqe | bf16 | top1
All variant settings are fastreid defaults (nothing tuned on the test set).

Usage: python tools/eval_variants.py --config-file configs/CARGO/visa_fix.yml \
           --weights logs/fuh/cargo_fix/model_best.pth --variant flip
"""
import argparse
import logging
import sys

import torch

sys.path.append('.')
from fastreid.config import get_cfg
from fastreid.engine import DefaultTrainer
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.logger import setup_logger


class TestTimeWrap(torch.nn.Module):
    """flip: average features of the image and its horizontal flip.
    Done here instead of TEST.FLIP because the built-in flip re-normalises images that
    preprocess_image already normalised in place.
    bf16: run the model under bf16 autocast, return fp32 features for the evaluator."""

    def __init__(self, model, flip=False, bf16=False):
        super().__init__()
        self.model, self.flip, self.bf16 = model, flip, bf16

    def _run(self, inputs, images):
        x = dict(inputs)
        x['images'] = images
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.bf16):
            return self.model(x).float()

    def forward(self, inputs):
        raw = inputs['images']
        out = self._run(inputs, raw.clone())
        if self.flip:
            out = (out + self._run(inputs, raw.flip(dims=[3]))) / 2
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config-file', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--variant', required=True, choices=['plain', 'flip', 'aqe', 'bf16', 'top1'])
    args = ap.parse_args()

    setup_logger(name='fastreid', distributed_rank=0)
    logging.getLogger('fastreid').setLevel(logging.WARNING)

    sd = torch.load(args.weights, map_location='cpu', weights_only=False)['model']
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.HEADS.NUM_CLASSES = sd['heads.weight'].shape[0]
    if args.variant == 'aqe':
        cfg.TEST.AQE.ENABLED = True
    if args.variant == 'top1':
        cfg.MODEL.BACKBONE.TOP_K = 1  # router weights are shape-independent of top-k
    model = DefaultTrainer.build_model(cfg)
    Checkpointer(model).load(args.weights)
    model.eval()

    wrapped = TestTimeWrap(model, flip=args.variant == 'flip', bf16=args.variant == 'bf16').cuda().eval()
    results = DefaultTrainer.test(cfg, wrapped)
    for name, r in results.items():
        print(f'RESULT {args.variant} {name} R1={r["Rank-1"]:.2f} mAP={r["mAP"]:.2f}')


if __name__ == '__main__':
    main()
