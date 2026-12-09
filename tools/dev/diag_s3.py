import sys, json, torch
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader
from signflip.data import build_dataset, collate, to_device, parts_to_abs
from signflip.engine import eval_slg
from signflip.model import SignFLIP, load_checkpoint
path = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(0.18)
ck = torch.load(path, map_location='cpu'); m = SignFLIP(ck['cfg']); print(load_checkpoint(m, path)[1])
m.cuda(); m.configure_stage(3, 3e-4)
ds = build_dataset('How2Sign', 'train', max_length=256, sample_mode='uniform', limit=32, seed=42)
dl = DataLoader(ds, batch_size=4, collate_fn=collate)
for mode in ('train', 'eval'):
    m.train(mode == 'train'); tot = {}; n = 0
    with torch.no_grad():
        for b in dl:
            torch.manual_seed(0); out = m.forward_stage3(to_device(b, 'cuda'))
            for k, v in out.items(): tot[k] = tot.get(k, 0) + float(v)
            n += 1
    print('forward in', mode, 'mode:', {k: round(v / n, 4) for k, v in tot.items()})
for gt in (True, False):
    s, _ = eval_slg(m, dl, 'cuda', gt_length=gt)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if not k.startswith('DTW_MPJPE2D_') or k.endswith(('all', 'hand'))})
# mean-pose baseline: every frame = dataset mean pose, GT length
from signflip.metrics import dtw_pose
from signflip.data import parts_conf
import numpy as np
gts = [(parts_to_abs(b['parts'])[i, :b['lengths'][i]].numpy(), parts_conf(b['parts'])[i, :b['lengths'][i]].numpy()) for b in dl for i in range(len(b['texts']))]
mean = np.concatenate([g for g, _ in gts]).mean(0)
print('mean-pose baseline dtw_mje:', round(float(np.mean([dtw_pose(np.repeat(mean[None], len(g), 0), g, c)[1] for g, c in gts])), 4))
