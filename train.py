"""SignFLIP reproduction: one entry point for the three training stages.

    python train.py --stage 1 --train_data How2Sign --output_dir <dir>
    python train.py --stage 2 --init_from <stage1>/best.pth ...
    python train.py --stage 3 --init_from <stage2>/best.pth --teacher_ckpt <stage1>/best.pth ...

Multi-GPU (pattern taken from Uni-Sign's trainers: torchrun + DistributedSampler
+ SyncBatchNorm + DDP, rank 0 evaluates while the others wait at a barrier):

    torchrun --nproc_per_node 4 train.py --stage 1 ...

`batch_size` in the config is the GLOBAL batch (split evenly over the ranks).
Re-running the same command resumes from <output_dir>/resume.pth (--resume auto).
Defaults come from configs/stage{N}.yaml; command-line values override them.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from signflip import dist as D
from signflip.data import build_dataset, collate, to_device
from signflip.engine import autocast, eval_slg, eval_slt, eval_stage1
from signflip.model import IMPL_VERSION, SignFLIP, checkpoint_state, load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--config", default="")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_data", default=None, help="e.g. How2Sign or OpenASL+How2Sign")
    p.add_argument("--eval_data", default=None)
    p.add_argument("--eval_split", default=None)
    p.add_argument("--init_from", default="")
    p.add_argument("--teacher_ckpt", default="")
    p.add_argument("--judge_ckpt", default="")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None, help="global batch (all GPUs together)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup_steps", type=int, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--amp", default=None, choices=["none", "bf16"])
    p.add_argument("--limit", type=int, default=0, help="use only N training samples")
    p.add_argument("--eval_limit", type=int, default=0)
    p.add_argument("--overfit", action="store_true", help="evaluate on the training subset")
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=1,
                   help="epochs between evaluations (checkpoints and resume state are written then)")
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_save", action="store_true")
    p.add_argument("--resume", default="auto", choices=["auto", "off"],
                   help="auto: continue from <output_dir>/resume.pth when it exists")
    p.add_argument("--exit_after_epoch", type=int, default=-1,
                   help="debug: evaluate, save and stop after this epoch index (simulated interruption)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--gpu_mem_fraction", type=float, default=0.0,
                   help="hard cap on this process's share of GPU memory (shared GPUs)")
    p.add_argument("--set", nargs="*", default=[], help="extra config overrides key=value")
    return p.parse_args()


def load_cfg(args):
    path = args.config or os.path.join(HERE, "configs", f"stage{args.stage}.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in ("train_data", "eval_data", "eval_split", "epochs", "batch_size", "lr",
                "warmup_steps", "grad_clip", "amp"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    for item in args.set:
        k, v = item.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    cfg["config_file"] = path
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse()
    cfg = load_cfg(args)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    distributed, local_rank = D.init_distributed_mode(device.type)
    world = D.get_world_size()
    main_proc = D.is_main_process()
    if on_gpu and args.gpu_mem_fraction > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    if main_proc:
        os.makedirs(args.output_dir, exist_ok=True)
    seed_all(args.seed + D.get_rank())
    stage = args.stage
    if cfg["batch_size"] % world:
        raise SystemExit(f"global batch_size {cfg['batch_size']} is not divisible by {world} processes")
    rank_batch = cfg["batch_size"] // world

    train_mode = "uniform" if (stage == 3 or args.overfit) else cfg.get("train_sample_mode", "random")
    train_set = build_dataset(cfg["train_data"], "train", max_length=cfg["max_length"],
                              sample_mode=train_mode, limit=args.limit, seed=args.seed)
    if args.overfit:
        eval_set = train_set
    else:
        eval_set = build_dataset(cfg["eval_data"], cfg["eval_split"], max_length=cfg["max_length"],
                                 sample_mode="uniform", limit=args.eval_limit, seed=args.seed)
    drop_last = distributed or len(train_set) > rank_batch
    sampler = DistributedSampler(train_set, shuffle=True, seed=args.seed, drop_last=True) if distributed else None
    train_loader = DataLoader(train_set, batch_size=rank_batch, shuffle=sampler is None, sampler=sampler,
                              drop_last=drop_last, num_workers=args.num_workers, collate_fn=collate,
                              pin_memory=on_gpu, persistent_workers=args.num_workers > 0)
    eval_loader = DataLoader(eval_set, batch_size=cfg.get("eval_batch_size", 32), shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate)

    model = SignFLIP(cfg)
    handoff = {}
    if args.init_from:
        _, handoff["init"] = load_checkpoint(model, args.init_from)
        print("init_from", args.init_from, handoff["init"])
    if stage == 3:
        if not args.teacher_ckpt:
            raise SystemExit("Stage 3 needs --teacher_ckpt (the Stage-1 pose encoder)")
        model.load_teacher(torch.load(args.teacher_ckpt, map_location="cpu")["model"])

    # ---- resume (model weights first; optimizer state after it is built) ----
    resume_path = os.path.join(args.output_dir, "resume.pth")
    last_path = os.path.join(args.output_dir, "last.pth")
    resume_state = None
    if args.resume == "auto" and os.path.exists(resume_path) and os.path.exists(last_path):
        _, handoff["resume"] = load_checkpoint(model, last_path)
        resume_state = torch.load(resume_path, map_location="cpu")
        print(f"resuming from {last_path}: epoch {resume_state['epoch'] + 1}, step {resume_state['step']}")

    if distributed and on_gpu:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.to(device)
    groups = model.configure_stage(stage, cfg["lr"])
    optimizer = torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                  weight_decay=cfg["weight_decay"])
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
    net = model
    if distributed:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if on_gpu else None, find_unused_parameters=True)

    judge = None
    if stage == 3 and args.judge_ckpt and main_proc:
        judge = SignFLIP(torch.load(args.judge_ckpt, map_location="cpu")["cfg"])  # its own settings
        load_checkpoint(judge, args.judge_ckpt)
        judge.to(device).eval()

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["epochs"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = cfg.get("warmup_steps", 0)

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta = {"args": vars(args), "cfg": cfg, "handoff": handoff, "train_samples": len(train_set),
            "eval_samples": len(eval_set), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "world_size": world, "batch_per_process": rank_batch,
            "trainable_params": n_train, "param_groups": [{"name": g["name"], "lr": g["lr"],
            "params": sum(p.numel() for p in g["params"])} for g in groups],
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if on_gpu else "cpu"}
    if main_proc:
        with open(os.path.join(args.output_dir, "run_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print(json.dumps({k: meta[k] for k in ("train_samples", "eval_samples", "steps_per_epoch", "total_steps",
                                               "world_size", "batch_per_process", "trainable_params",
                                               "param_groups")}))

    log_path = os.path.join(args.output_dir, "log.jsonl")
    select_key, select_sign = {1: ("loss", -1), 2: ("bleu4", 1), 3: ("dtw", -1)}[stage]
    best, step, start_epoch, done = None, 0, 0, False
    if resume_state is not None:
        best, step, start_epoch = resume_state["best"], resume_state["step"], resume_state["epoch"] + 1
    first_step = step
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    def evaluate(epoch):
        """Rank 0 only: evaluate, write last/best checkpoints and the resume state."""
        nonlocal best
        if stage == 1:
            scores = eval_stage1(model, eval_loader, device, cfg["amp"])
        elif stage == 2:
            scores, preds = eval_slt(model, eval_loader, device, cfg["amp"], cfg.get("num_beams", 4))
            with open(os.path.join(args.output_dir, "eval_preds.jsonl"), "w") as f:
                for row in preds:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            scores, _ = eval_slg(model, eval_loader, device, cfg["amp"], judge=judge)
        record = {"type": "eval", "epoch": epoch, "step": step, **scores}
        print(json.dumps(record, ensure_ascii=False))
        with open(log_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        value = scores[select_key] * select_sign
        is_best = best is None or value > best
        if is_best:
            best = value
        if not args.no_save:
            payload = {"model": checkpoint_state(model, stage), "stage": stage, "epoch": epoch,
                       "impl_version": IMPL_VERSION,
                       "step": step, "cfg": cfg, "scores": scores}
            atomic_save(payload, last_path)
            if is_best:
                atomic_save(payload, os.path.join(args.output_dir, "best.pth"))
            atomic_save({"optimizer": optimizer.state_dict(), "epoch": epoch, "step": step, "best": best},
                        resume_path)
        model.train()

    model.train()
    for epoch in range(start_epoch, cfg["epochs"]):
        if step >= total_steps:
            break
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in train_loader:
            factor = lr_factor(step)
            for group in optimizer.param_groups:
                group["lr"] = cfg["lr"] * group["lr_scale"] * factor
            batch = to_device(batch, device)
            with autocast(cfg["amp"]):
                out = net(batch)
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}: {out}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip", 0) > 0:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], cfg["grad_clip"])
            optimizer.step()
            step += 1
            if main_proc and (step % args.log_every == 0 or step == first_step + 1):
                record = {"type": "train", "epoch": epoch, "step": step, "lr": cfg["lr"] * factor,
                          "sec_per_step": (time.time() - t_start) / (step - first_step),
                          "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if on_gpu else 0.0,
                          **{k: float(v) for k, v in out.items()}}
                print(json.dumps(record))
                with open(log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
            if step >= total_steps:
                done = True
                break
        stop_here = epoch == args.exit_after_epoch
        if (epoch + 1) % args.eval_every == 0 or done or epoch + 1 == cfg["epochs"] or stop_here:
            if main_proc:
                evaluate(epoch)
            D.barrier()
        if done or stop_here:
            break
    if main_proc:
        print("finished", {"steps": step, "minutes": (time.time() - t_start) / 60})


if __name__ == "__main__":
    main()
