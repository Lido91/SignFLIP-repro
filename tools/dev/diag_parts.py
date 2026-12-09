"""Per-part error of Stage-1 reconstruction and Stage-3 generation on the 32-clip subset,
plus a figure with zoomed hands. Usage:
    python tools/dev/diag_parts.py <stage1.pth> [<stage3.pth>] --out <png prefix>
"""
import argparse, os, sys
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader
from signflip.data import build_dataset, collate, to_device, parts_to_abs, parts_conf, PART_ORDER
from signflip.model import SignFLIP, load_checkpoint, span_mask
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from visualize_pose import draw, HAND, FACE

ap = argparse.ArgumentParser()
ap.add_argument("stage1"); ap.add_argument("stage3", nargs="?", default="")
ap.add_argument("--out", default=""); ap.add_argument("--device", default="cuda")
ap.add_argument("--clips", default="0,5"); ap.add_argument("--limit", type=int, default=32)
ap.add_argument("--split", default="train")
args = ap.parse_args()
dev = args.device


def load(path):
    ck = torch.load(path, map_location="cpu"); m = SignFLIP(ck["cfg"]); load_checkpoint(m, path)
    return m.to(dev).eval()


ds = build_dataset("How2Sign", args.split, max_length=256, sample_mode="uniform", limit=args.limit, seed=42)
batches = [to_device(b, dev) for b in DataLoader(ds, batch_size=4, collate_fn=collate)]


def weights(b, p):
    return ((b["parts"][p][..., 2] > 0) & b["frame_valid"][:, :, None]).float()


# dataset mean pose and per-clip mean pose
num = {p: 0 for p in PART_ORDER}; den = {p: 0 for p in PART_ORDER}
for b in batches:
    for p in PART_ORDER:
        w = weights(b, p)
        num[p] = num[p] + (b["parts"][p][..., :2] * w[..., None]).sum((0, 1)); den[p] = den[p] + w.sum((0, 1))[:, None]
mean = {p: num[p] / den[p].clamp(min=1) for p in PART_ORDER}


def clip_mean(b):
    out = {}
    for p in PART_ORDER:
        w = weights(b, p)[..., None]
        m = (b["parts"][p][..., :2] * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
        out[p] = m.expand(-1, b["parts"][p].shape[1], -1, -1)
    return out


torch.manual_seed(0)
m1 = load(args.stage1)
m3 = load(args.stage3) if args.stage3 else None
methods = {
    "dataset_mean": lambda b: {p: mean[p][None, None].expand(*b["parts"][p].shape[:2], -1, -1) for p in PART_ORDER},
    "clip_mean": clip_mean,
    "s1_ae_unmasked": lambda b: m1.pose_decoder(m1.pose_encoder(b["parts"])),
    "s1_ae_masked": lambda b: m1.pose_decoder(m1.pose_encoder(
        b["parts"], span_mask(b["lengths"], b["frame_valid"].shape[1], 24, m1.cfg.get("mpm_n", 8)))),
}
if m3 is not None:
    methods["s3_decoder_on_teacher_feat"] = lambda b: m3.pose_decoder(m3.teacher_encoder(b["parts"]))
    methods["s3_gen_gt_len"] = lambda b: {p: v[..., :2] for p, v in
                                          m3.generate_pose(b["texts"], b["langs"], b["lengths"])["parts"].items()}

acc = {k: {p: [0.0, 0.0] for p in PART_ORDER} for k in methods}
keep = {}
with torch.no_grad():
    for bi, b in enumerate(batches):
        for k, fn in methods.items():
            pred = fn(b)
            for p in PART_ORDER:
                w = weights(b, p)
                d = (pred[p][..., :2].float() - b["parts"][p][..., :2]).norm(dim=-1)
                acc[k][p][0] += float((d * w).sum()); acc[k][p][1] += float(w.sum())
            keep[(k, bi)] = {p: pred[p][..., :2].float().cpu() for p in PART_ORDER}
        keep[("gt", bi)] = {p: b["parts"][p].cpu() for p in PART_ORDER}

# GT spread per part (mean joint distance to dataset mean = dataset_mean row)
print(f"{'part-space mean joint error':30s}" + "".join(f"{p:>10s}" for p in PART_ORDER))
for k in methods:
    print(f"{k:30s}" + "".join(f"{acc[k][p][0] / max(acc[k][p][1], 1):10.4f}" for p in PART_ORDER))
print(f"{'ratio to dataset_mean':30s}")
for k in methods:
    print(f"{k:30s}" + "".join(
        f"{acc[k][p][0] / max(acc[k][p][1], 1) / (acc['dataset_mean'][p][0] / acc['dataset_mean'][p][1]):10.2f}"
        for p in PART_ORDER))

if args.out:
    show = [k for k in ("s1_ae_unmasked", "s1_ae_masked", "s3_gen_gt_len") if k in methods]
    for ci in [int(c) for c in args.clips.split(",")]:
        bi, bj = divmod(ci, 4)
        L = int(batches[bi]["lengths"][bj]); ts = np.linspace(0, L - 1, 8).round().astype(int)
        rows = [("gt", keep[("gt", bi)])] + [(k, keep[(k, bi)]) for k in show]
        fig, axes = plt.subplots(3 * len(rows), 8, figsize=(12.8, 4.6 * len(rows)), squeeze=False)
        for r, (name, parts) in enumerate(rows):
            full = parts_to_abs({p: v[bj] for p, v in parts.items()}).numpy()
            for c, t in enumerate(ts):
                ax = axes[3 * r][c]; draw(ax, full[t]); ax.set_title(f"{name} t={t}", fontsize=7)
                for rr, (p, col) in enumerate((("left", "tab:blue"), ("right", "tab:green"))):
                    ax = axes[3 * r + 1 + rr][c]; j = parts[p][bj, t, :, :2].numpy()
                    for a, bb in HAND:
                        ax.plot(j[[a, bb], 0], j[[a, bb], 1], color=col, lw=1)
                    ax.set_xlim(-0.2, 0.2); ax.set_ylim(0.2, -0.2); ax.set_aspect("equal")
                    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{name} {p} hand (zoom)", fontsize=6)
        fig.suptitle(batches[bi]["texts"][bj][:150], fontsize=8); fig.tight_layout()
        out = f"{args.out}_{ci}.png"; fig.savefig(out, dpi=110); plt.close(fig); print("saved", out)
