"""SignFLIP reproduction: evaluation entry point.

    # translation (BLEU / ROUGE-L)
    python evaluate.py --task slt --ckpt <stage2 or stage3>/best.pth --dataset How2Sign --split test
    # generation (DTW, length error, back-translation BLEU with a fixed SLT judge)
    python evaluate.py --task slg --ckpt <stage3>/best.pth --judge_ckpt <stage2>/best.pth \
        --dataset How2Sign --split test [--gt_length]

--gt_length feeds the reference frame count to the generator (oracle); without
it the model's own length prediction is used. The result file records which.
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from signflip.data import build_dataset, collate
from signflip.engine import eval_slg, eval_slt
from signflip.model import SignFLIP, load_checkpoint


def build(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = SignFLIP(ckpt["cfg"])
    _, info = load_checkpoint(model, path)
    print("loaded", path, "stage", ckpt.get("stage"), info)
    return model.to(device).eval(), ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["slt", "slg"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--judge_ckpt", default="")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42, help="subset seed, same default as train.py")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--gt_length", action="store_true",
                    help="NOT the paper's setting: generate with the reference length instead of the predicted one")
    ap.add_argument("--diagnostics", action="store_true",
                    help="also print values the paper does not report (length error, hand amplitude, ...)")
    ap.add_argument("--amp", default="none", choices=["none", "bf16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu_mem_fraction", type=float, default=0.0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and args.gpu_mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    model, ckpt = build(args.ckpt, device)
    data = build_dataset(args.dataset, args.split, max_length=ckpt["cfg"]["max_length"],
                         sample_mode="uniform", limit=args.limit, seed=args.seed)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate)
    record = {"task": args.task, "ckpt": args.ckpt, "ckpt_stage": ckpt.get("stage"),
              "dataset": args.dataset, "split": args.split, "limit": args.limit}
    preds = None
    if args.task == "slt":
        scores, preds = eval_slt(model, loader, device, args.amp, args.num_beams)
    else:
        judge = build(args.judge_ckpt, device)[0] if args.judge_ckpt else None
        record["judge_ckpt"] = args.judge_ckpt
        scores, _ = eval_slg(model, loader, device, args.amp, judge=judge, gt_length=args.gt_length,
                             diagnostics=args.diagnostics)
    record.update(scores)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        if preds is not None:
            with open(os.path.splitext(args.out)[0] + "_preds.jsonl", "w") as f:
                for row in preds:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
