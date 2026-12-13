"""Uniform model soup: average the weights of several fine-tuned ViSA checkpoints (same architecture,
same pretrained init). Usage: python experiments/make_soup.py OUT.pth ckpt1.pth ckpt2.pth ..."""
import sys, torch
out, paths = sys.argv[1], sys.argv[2:]
sds = [torch.load(p, map_location='cpu', weights_only=False)['model'] for p in paths]
avg = {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v
       for k, v in sds[0].items()}
torch.save({'model': avg}, out)
print('soup of', len(paths), '->', out)
