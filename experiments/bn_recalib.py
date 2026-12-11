"""Re-estimate BatchNorm running statistics of a (souped) ViSA model on the training set.

After averaging weights (model soup / SWA) the BN running mean/var are an average of the ingredients'
statistics and no longer match the souped network's activations (cf. torch.optim.swa_utils.update_bn).
Only BN layers are put in train mode (cumulative average, momentum=None); everything else stays in eval
mode, so drop-path etc. are off. Uses test-time transforms on training images.

Usage: python experiments/bn_recalib.py CONFIG IN.pth OUT.pth [num_batches]
"""
import sys, torch
sys.path.insert(0, '.')
from fastreid.config import get_cfg
from fastreid.modeling import build_model
from fastreid.data.build import build_reid_train_loader
from fastreid.data.transforms import build_transforms

cfg_path, src, dst = sys.argv[1:4]
nb = int(sys.argv[4]) if len(sys.argv) > 4 else 100
cfg = get_cfg(); cfg.merge_from_file(cfg_path); cfg.MODEL.BACKBONE.PRETRAIN = False
cfg.SOLVER.IMS_PER_BATCH = 256

model = build_model(cfg)
model.load_state_dict(torch.load(src, map_location='cpu', weights_only=False)['model'])
model.cuda().eval()
bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
for m in bns:
    m.reset_running_stats(); m.momentum = None; m.train()
print(f'{len(bns)} BN layers, {nb} batches x {cfg.SOLVER.IMS_PER_BATCH}')

loader = build_reid_train_loader(cfg, transforms=build_transforms(cfg, is_train=False))
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    for i, batch in enumerate(loader):
        if i >= nb: break
        batch['images'] = batch['images'].cuda(non_blocking=True)
        batch['camids'] = batch['camids'].cuda(non_blocking=True)
        model(batch)
torch.save({'model': model.state_dict()}, dst)
print('saved', dst)
