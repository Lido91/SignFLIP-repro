"""Phase 1 checks on real data: data parity, shapes, losses, gradients, frozen
parameters, one optimizer step per stage, checkpoint round-trip and hand-off.

    python tools/smoke_test.py --dataset How2Sign --out /data/hwu/SignFLIP_repo/out/smoke
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from signflip.data import PART_JOINTS, PART_ORDER, build_dataset, collate, parts_from_keypoints, to_device  # noqa: E402
from signflip.model import IMPL_VERSION, SignFLIP, checkpoint_state, load_checkpoint, span_mask  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def data_parity(dataset, n=20):
    """Our vectorised keypoint pipeline == Uni-Sign's load_part_kp."""
    from signflip.data import UNISIGN_ROOT   # a checkout of the Uni-Sign repository
    sys.path.insert(0, UNISIGN_ROOT)
    cwd = os.getcwd()
    os.chdir(UNISIGN_ROOT)
    import datasets as unisign_datasets
    os.chdir(cwd)
    worst, n = 0.0, min(n, len(dataset.items))
    for i in range(n):
        item = dataset.items[i]
        with open(os.path.join(dataset.pose_dir, item["video_path"].replace(".mp4", ".pkl")), "rb") as f:
            pose = pickle.load(f)
        start = pose.get("start", 0)
        end = pose.get("end", len(pose["scores"]))
        idx = list(range(start, min(end, start + 256)))
        ref = unisign_datasets.load_part_kp([pose["keypoints"][j] for j in idx],
                                            [pose["scores"][j] for j in idx], force_ok=True)
        kp = np.asarray(pose["keypoints"], dtype=np.float64)[idx, 0]
        sc = np.asarray(pose["scores"], dtype=np.float64)[idx, 0]
        ours = parts_from_keypoints(kp, sc)
        for part in PART_ORDER:
            worst = max(worst, float((ours[part] - ref[part].float()).abs().max()))
    check("data: parity with Uni-Sign load_part_kp", worst < 1e-5, f"max abs diff {worst:.2e} over {n} clips")


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def changed_groups(before, model):
    after = model.state_dict()
    changed, same = set(), set()
    for k, v in after.items():
        if v.dtype.is_floating_point and not torch.equal(v, before[k]):
            changed.add(k)
        else:
            same.add(k)
    return changed, same


def stage_step(model, cfg, stage, batch, expect_train, expect_frozen):
    groups = model.configure_stage(stage, cfg["lr"])
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
    model.train()
    before = snapshot(model)
    out = model(batch)
    check(f"stage{stage}: losses finite", all(torch.isfinite(v).all() for v in out.values()),
          {k: round(float(v), 4) for k, v in out.items()})
    opt.zero_grad()
    out["loss"].backward()
    named = dict(model.named_parameters())
    no_grad = [n for n, p in named.items() if p.requires_grad and p.grad is None]
    bad = [n for n, p in named.items() if p.grad is not None and not torch.isfinite(p.grad).all()]
    check(f"stage{stage}: every trainable parameter received a gradient", not no_grad, no_grad[:5])
    check(f"stage{stage}: gradients finite", not bad, bad[:5])
    leak = [n for n, p in named.items() if not p.requires_grad and p.grad is not None]
    check(f"stage{stage}: no gradient on frozen parameters", not leak, leak[:5])
    opt.step()
    changed, same = changed_groups(before, model)
    for prefix in expect_train:
        hit = [k for k in changed if k.startswith(prefix)]
        check(f"stage{stage}: '{prefix}' updated", len(hit) > 0, f"{len(hit)} tensors changed")
    for prefix in expect_frozen:
        hit = [k for k in changed if k.startswith(prefix)]
        check(f"stage{stage}: '{prefix}' unchanged (weights and BatchNorm statistics)", not hit, hit[:3])
    return {k: float(v) for k, v in out.items()}, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="How2Sign")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    device = torch.device(args.device)
    cfgs = {s: yaml.safe_load(open(os.path.join(HERE, "configs", f"stage{s}.yaml"))) for s in (1, 2, 3)}

    ds = build_dataset(args.dataset, "train", max_length=256, sample_mode="uniform", limit=16, seed=0)
    data_parity(ds)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate)
    cpu_batch = next(iter(loader))
    B, T = cpu_batch["frame_valid"].shape
    shapes = {p: tuple(cpu_batch["parts"][p].shape) for p in PART_ORDER}
    check("data: part shapes [B,T,V,3]", all(shapes[p] == (B, T, PART_JOINTS[p], 3) for p in PART_ORDER), shapes)
    check("data: frame mask matches lengths",
          torch.equal(cpu_batch["frame_valid"].sum(1), cpu_batch["lengths"]), cpu_batch["lengths"].tolist())
    check("data: coordinates within [-1, 1]",
          all(cpu_batch["parts"][p][..., :2].abs().max() <= 1 for p in PART_ORDER))
    check("data: one sentence per clip", len(cpu_batch["texts"]) == B and all(cpu_batch["texts"]),
          cpu_batch["texts"][0][:60])
    batch = to_device(cpu_batch, device)

    fm = span_mask(batch["lengths"], T, 24, 8)
    per_win = fm[0, : (int(batch["lengths"][0]) // 24) * 24].view(-1, 24).sum(1)
    check("stage1: span mask = 8 consecutive frames per full 24-frame window",
          bool((per_win == 8).all()) and not bool((fm & ~batch["frame_valid"]).any()), per_win.tolist()[:6])

    # ---------------------------------------------------------------- stage 1
    model = SignFLIP(cfgs[1]).to(device)
    feats = model.pose_encoder(batch["parts"])
    recon = model.pose_decoder(feats)
    D = model.mt5.config.d_model
    check("model: pose encoder output [B,T,D]", feats.shape == (B, T, D), tuple(feats.shape))
    check("model: pose decoder output [B,T,V,2] per part",
          all(recon[p].shape == (B, T, PART_JOINTS[p], 2) for p in PART_ORDER))
    losses1, _ = stage_step(model, cfgs[1], 1, batch, ["pose_encoder", "pose_decoder"], ["mt5", "nar"])
    ck1 = os.path.join(args.out, "stage1.pth")
    torch.save({"model": checkpoint_state(model, 1), "stage": 1, "cfg": cfgs[1], "impl_version": IMPL_VERSION}, ck1)
    model.eval()
    with torch.no_grad():
        ref_feat = model.pose_encoder(batch["parts"])

    # reload + hand-off to stage 2
    model2 = SignFLIP(cfgs[2])
    _, info = load_checkpoint(model2, ck1)
    check("handoff 1->2: only mT5/teacher absent from the Stage-1 checkpoint",
          set(info["missing_groups"]) <= {"mt5", "teacher_encoder"} and not info["unexpected"], info["missing_groups"])
    model2.to(device).eval()
    with torch.no_grad():
        again = model2.pose_encoder(batch["parts"])
    check("checkpoint: reloaded pose encoder reproduces features", torch.allclose(ref_feat, again, atol=1e-5),
          float((ref_feat - again).abs().max()))

    # ---------------------------------------------------------------- stage 2
    losses2, _ = stage_step(model2, cfgs[2], 2, batch, ["pose_encoder", "mt5.encoder", "mt5.decoder"],
                            ["pose_decoder", "nar"])
    hyps = model2.eval().translate(batch, num_beams=2, max_new_tokens=20)
    check("stage2: beam search returns one string per clip", len(hyps) == B, hyps[0][:50])
    ck2 = os.path.join(args.out, "stage2.pth")
    torch.save({"model": checkpoint_state(model2, 2), "stage": 2, "cfg": cfgs[2], "impl_version": IMPL_VERSION}, ck2)

    # ---------------------------------------------------------------- stage 3
    model3 = SignFLIP(cfgs[3])
    _, info = load_checkpoint(model3, ck2)
    check("handoff 2->3: only the teacher absent from the Stage-2 checkpoint",
          info["missing_groups"] in ([], ["teacher_encoder"]) and not info["unexpected"], info["missing_groups"])
    model3.load_teacher(torch.load(ck1, map_location="cpu")["model"])
    model3.to(device)
    t_sd, s1_sd = model3.teacher_encoder.state_dict(), torch.load(ck1, map_location="cpu")["model"]
    check("stage3: teacher == Stage-1 pose encoder",
          all(torch.equal(v.cpu(), s1_sd["pose_encoder." + k]) for k, v in t_sd.items()))
    # The mT5 encoder is trained (paper Sec. 3.3). Its token embedding is the
    # module mT5 shares with its decoder, so only the decoder's own blocks and
    # the output head are expected to stay fixed.
    losses3, groups = stage_step(model3, cfgs[3], 3, batch, ["nar", "mt5.encoder.block", "mt5.shared", "pose_decoder"],
                                 ["teacher_encoder", "pose_encoder", "mt5.decoder.block", "mt5.decoder.final_layer_norm",
                                  "mt5.lm_head"])
    lrs = {g["name"]: g["lr"] for g in groups}
    check("stage3: mT5 encoder / pose decoder at 1 % of the NAR learning rate",
          abs(lrs["mt5_encoder"] / lrs["nar"] - 0.01) < 1e-9 and abs(lrs["pose_decoder"] / lrs["nar"] - 0.01) < 1e-9, lrs)

    model3.eval()
    gen = model3.generate_pose(batch["texts"], batch["langs"])
    check("stage3: inference uses the predicted length (no ground-truth length passed)",
          gen["lengths"].shape == (B,) and gen["parts"]["left"].shape[1] == int(gen["lengths"].max()),
          {"pred": gen["lengths"].tolist(), "gt": batch["lengths"].tolist()})
    check("stage3: generated parts follow the encoder input schema",
          all(gen["parts"][p].shape[2:] == (PART_JOINTS[p], 3) for p in PART_ORDER))
    bt = model3.translate(gen, num_beams=2, max_new_tokens=20)
    check("stage3: generated pose can be back-translated", len(bt) == B)

    summary = {"dataset": args.dataset, "batch": B, "frames": T, "losses": {"stage1": losses1, "stage2": losses2,
               "stage3": losses3}, "passed": sum(r["ok"] for r in RESULTS), "total": len(RESULTS), "checks": RESULTS}
    with open(os.path.join(args.out, "smoke_report.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    for name in ("stage1.pth", "stage2.pth"):
        os.remove(os.path.join(args.out, name))
    print(f"\n{summary['passed']}/{summary['total']} checks passed")
    sys.exit(0 if summary["passed"] == summary["total"] else 1)


if __name__ == "__main__":
    main()
