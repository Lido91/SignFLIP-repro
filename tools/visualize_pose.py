"""Draw ground-truth (and optionally generated) 69-joint poses as a frame strip.

    python tools/visualize_pose.py --dataset How2Sign --split train --index 0 --out gt.png
    python tools/visualize_pose.py --ckpt <stage3>/best.pth --dataset How2Sign --split heldout --index 0 --out gen.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from signflip.data import build_dataset, collate, parts_conf, parts_to_abs, to_device  # noqa: E402

BODY = [(0, 1), (0, 2), (0, 3), (0, 4), (3, 4), (3, 5), (5, 7), (4, 6), (6, 8)]
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
FACE = [(i, i + 1) for i in range(8)] + [(i, i + 1) for i in range(9, 16)] + [(16, 9)]
GROUPS = [(0, BODY, "tab:orange"), (9, HAND, "tab:blue"), (30, HAND, "tab:green"), (51, FACE, "tab:cyan")]


def draw(ax, joints, conf=None):
    for offset, edges, color in GROUPS:
        for a, b in edges:
            i, j = offset + a, offset + b
            if conf is not None and (conf[i] <= 0 or conf[j] <= 0):
                continue
            ax.plot(joints[[i, j], 0], joints[[i, j], 1], color=color, lw=1)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(1.6, -1.3); ax.set_aspect("equal"); ax.axis("off")


def strip(rows, labels, title, out, n=8):
    fig, axes = plt.subplots(len(rows), n, figsize=(1.6 * n, 1.9 * len(rows)), squeeze=False)
    for r, (joints, conf) in enumerate(rows):
        for c, t in enumerate(np.linspace(0, len(joints) - 1, n).round().astype(int)):
            draw(axes[r][c], joints[t], None if conf is None else conf[t])
            axes[r][c].set_title(f"{labels[r]} t={t}", fontsize=7)
    fig.suptitle(title[:140], fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="How2Sign")
    ap.add_argument("--split", default="train")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = build_dataset(args.dataset, args.split, max_length=256, sample_mode="uniform", limit=args.limit, seed=args.seed)
    batch = collate([ds[args.index]])
    gt = parts_to_abs(batch["parts"])[0].numpy()
    conf = parts_conf(batch["parts"])[0].numpy()
    rows, labels = [(gt, conf)], ["GT"]
    if args.ckpt:
        from signflip.model import SignFLIP, load_checkpoint
        ckpt = torch.load(args.ckpt, map_location="cpu")
        model = SignFLIP(ckpt["cfg"])
        load_checkpoint(model, args.ckpt)
        model.to(args.device).eval()
        gen = model.generate_pose(batch["texts"], batch["langs"])
        rows.append((parts_to_abs(gen["parts"])[0].cpu().numpy(), None))
        labels.append(f"gen (pred len {int(gen['lengths'][0])})")
    strip(rows, labels, f"{batch['names'][0]} | {batch['texts'][0]}", args.out)
    print("saved", args.out, "frames", len(gt))


if __name__ == "__main__":
    main()
