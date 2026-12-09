"""Stage-2 overfit diagnostic: is the gap between training loss and decoded text a BatchNorm train/eval effect?"""
import sys, torch
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader
from signflip.data import build_dataset, collate, to_device
from signflip.model import SignFLIP, load_checkpoint
path = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(0.3)
ck = torch.load(path, map_location='cpu'); m = SignFLIP(ck['cfg']); load_checkpoint(m, path); m.cuda()
m.configure_stage(2, 3e-4)
ds = build_dataset('How2Sign', 'train', max_length=256, sample_mode='uniform', limit=32, seed=42)
dl = DataLoader(ds, batch_size=8, collate_fn=collate)
batches = [to_device(b, 'cuda') for b in dl]
def run(tag):
    with torch.no_grad():
        loss = sum(float(m.forward_stage2(b)['loss']) for b in batches) / len(batches)
        hyp = sum((m.translate(b) for b in batches), [])
    ref = sum((b['texts'] for b in batches), [])
    print(f'{tag}: teacher-forced loss {loss:.4f}, exact match {sum(h.strip() == r.strip() for h, r in zip(hyp, ref))}/32')
m.eval(); run('pose encoder BatchNorm uses running statistics (eval mode)')
m.eval(); m.pose_encoder.train(); run('pose encoder BatchNorm uses batch statistics (as in training)')
