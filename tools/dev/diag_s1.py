import sys, torch, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader
from signflip.data import build_dataset, collate, to_device, parts_to_abs, parts_conf, PART_ORDER
from signflip.model import SignFLIP, load_checkpoint, masked_smooth_l1
path = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(0.18)
ck = torch.load(path, map_location='cpu'); m = SignFLIP(ck['cfg']); load_checkpoint(m, path); m.cuda().eval()
ds = build_dataset('How2Sign', 'train', max_length=256, sample_mode='uniform', limit=32, seed=42)
dl = DataLoader(ds, batch_size=4, collate_fn=collate)
batches = [to_device(b, 'cuda') for b in dl]
# dataset mean pose in part space
num = {p: 0 for p in PART_ORDER}; den = {p: 0 for p in PART_ORDER}
for b in batches:
    for p in PART_ORDER:
        w = ((b['parts'][p][..., 2] > 0) & b['frame_valid'][:, :, None]).float()
        num[p] = num[p] + (b['parts'][p][..., :2] * w[..., None]).sum((0, 1)); den[p] = den[p] + w.sum((0, 1))[:, None]
mean = {p: num[p] / den[p].clamp(min=1) for p in PART_ORDER}
def abs_err(pred, b):
    pa = parts_to_abs(pred); ga = parts_to_abs(b['parts']); c = (parts_conf(b['parts']) > 0) & b['frame_valid'][:, :, None]
    d = (pa - ga).norm(dim=-1)
    return float((d * c).sum()), float(c.sum())
res = {}
with torch.no_grad():
    for name in ('mean_pose', 'autoencoder_unmasked'):
        l = 0; e = 0; n = 0
        for b in batches:
            if name == 'mean_pose':
                pred = {p: mean[p][None, None].expand(*b['parts'][p].shape[:2], -1, -1) for p in PART_ORDER}
            else:
                pred = m.pose_decoder(m.pose_encoder(b['parts']))
            l += float(masked_smooth_l1(pred, b['parts'], b['frame_valid'])); a, c = abs_err(pred, b); e += a; n += c
        res[name] = (round(l / len(batches), 5), round(e / n, 4))
print('(SmoothL1 in part space, mean joint error in absolute space):', res)
