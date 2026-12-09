import sys, torch
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader
from signflip.data import build_dataset, collate, to_device
from signflip.model import SignFLIP, load_checkpoint
torch.cuda.set_per_process_memory_fraction(0.18)
path = sys.argv[1]
ck = torch.load(path, map_location='cpu'); m = SignFLIP(ck['cfg']); load_checkpoint(m, path); m.cuda()
m.configure_stage(1, 3e-4); m.train()
ds = build_dataset('How2Sign', 'train', max_length=256, sample_mode='uniform', limit=32, seed=42)
b = to_device(next(iter(DataLoader(ds, batch_size=4, collate_fn=collate))), 'cuda')
for alpha in (0.0, 0.05):
    m.cfg['alpha'] = alpha; m.zero_grad(); out = m(b); out['loss'].backward()
    for name, mod in (('pose_encoder', m.pose_encoder), ('pose_decoder', m.pose_decoder)):
        g = torch.cat([p.grad.abs().flatten() for p in mod.parameters() if p.grad is not None])
        print(f'alpha={alpha} {name}: median |grad| {g.median():.2e}, 90th pct {g.quantile(0.9) if g.numel() < 1e7 else g[::7].quantile(0.9):.2e}, share below Adam eps 1e-8: {(g < 1e-8).float().mean():.2%}')
