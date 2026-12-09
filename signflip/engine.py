"""Evaluation loops shared by train.py, evaluate.py and the tools."""
import numpy as np
import torch

from .data import DATASETS, parts_conf, parts_to_abs, to_device
from .metrics import dtw_pose, translation_scores
from .pose2d_metrics import PART_SLICES, masked_dtw_cost, pack_pose_parts


def autocast(amp):
    return torch.autocast("cuda", dtype=torch.bfloat16,
                          enabled=(amp == "bf16" and torch.cuda.is_available()))


@torch.no_grad()
def eval_stage1(model, loader, device, amp="none", seed=0):
    model.eval()
    gen_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)                      # fixed masks across evaluations
    sums, n = {}, 0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(amp):
            out = model.forward_stage1(batch)
        b = len(batch["texts"])
        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + float(v) * b
        n += b
    torch.random.set_rng_state(gen_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def eval_slt(model, loader, device, amp="none", num_beams=4, max_new_tokens=100):
    model.eval()
    refs, hyps, names, lang = [], [], [], "English"
    for batch in loader:
        batch = to_device(batch, device)
        lang = batch["langs"][0]
        with autocast(amp):
            hyps += model.translate(batch, num_beams, max_new_tokens)
        refs += batch["texts"]
        names += batch["names"]
    scores = translation_scores(refs, hyps, lang)
    scores["n"] = len(refs)
    return scores, [{"name": n, "ref": r, "hyp": h} for n, r, h in zip(names, refs, hyps)]


@torch.no_grad()
def eval_slg(model, loader, device, amp="none", judge=None, gt_length=False, keep=0,
             diagnostics=False):
    """Text -> pose, with the metrics the paper reports for SLG (Sec. 4.2):
    DTW, DTW-MJE and back-translation BLEU-4.

    judge: the back-translation model, an SLT model that takes pose sequences
    and was trained on the same dataset (the protocol of Saunders et al. 2020,
    which the paper cites). None = no back-translation.
    gt_length=False (default) uses the predicted length, as the paper describes.
    diagnostics=True adds values the paper does NOT report (length error, hand
    amplitude, part-wise DTW, ground-truth poses through the judge)."""
    model.eval()
    dtw, mje, len_err, len_rel = [], [], [], []
    amp_pred, amp_gt = [], []
    refs, bt_hyps, gt_hyps, lang, samples = [], [], [], "English", []
    local = {k: [] for k in PART_SLICES}         # Uni-Sign/SOKE DTW-MPJPE2D protocol
    for batch in loader:
        batch = to_device(batch, device)
        lang = batch["langs"][0]
        with autocast(amp):
            gen = model.generate_pose(batch["texts"], batch["langs"],
                                      lengths=batch["lengths"] if gt_length else None)
        pred_abs = parts_to_abs(gen["parts"]).cpu().numpy()
        gt_abs = parts_to_abs(batch["parts"]).cpu().numpy()
        gt_conf = parts_conf(batch["parts"]).cpu().numpy()
        pred_xy = pack_pose_parts(gen["parts"])[0].cpu().numpy()
        gt_xy, gt_c = (x.cpu().numpy() for x in pack_pose_parts(batch["parts"]))
        for i in range(len(batch["texts"])):
            lp, lg = int(gen["lengths"][i]), int(batch["lengths"][i])
            rst = pred_xy[i, :lp].reshape(lp, 69, 2)
            ref = gt_xy[i, :lg].reshape(lg, 69, 2)
            for part, sl in PART_SLICES.items():
                value = masked_dtw_cost(rst[:, sl], ref[:, sl], gt_c[i, :lg, sl])
                if value is not None:
                    local[part].append(value)
            res = dtw_pose(pred_abs[i, :lp], gt_abs[i, :lg], gt_conf[i, :lg])
            if res is not None:
                dtw.append(res[0]); mje.append(res[1])
            len_err.append(abs(lp - lg)); len_rel.append(abs(lp - lg) / lg)
            # hand-motion amplitude (std over time of wrist-relative hand joints)
            for side in ("left", "right"):
                amp_pred.append(float(gen["parts"][side][i, :lp, :, :2].std(0).mean()))
                seen = batch["parts"][side][i, :lg]
                amp_gt.append(float(seen[..., :2].std(0).mean()))
            if len(samples) < keep:
                samples.append({"name": batch["names"][i], "text": batch["texts"][i],
                                "pred": pred_abs[i, :lp], "gt": gt_abs[i, :lg],
                                "conf": gt_conf[i, :lg]})
        if judge is not None:
            with autocast(amp):
                bt_hyps += judge.translate(gen)
                if diagnostics:
                    gt_hyps += judge.translate(batch)
            refs += batch["texts"]
    out = {"dtw": float(np.mean(dtw)), "dtw_mje": float(np.mean(mje)),
           "length_source": "ground_truth" if gt_length else "predicted", "n": len(len_err)}
    if judge is not None:
        out["bt_bleu4"] = translation_scores(refs, bt_hyps, lang)["bleu4"]
    if diagnostics:
        out["len_mae"] = float(np.mean(len_err))
        out["len_rel_err"] = float(np.mean(len_rel))
        out["hand_amp_ratio"] = float(np.mean(amp_pred) / max(np.mean(amp_gt), 1e-8))
        for part, values in local.items():       # accumulated cost, part-local coordinates
            if values:
                out[f"DTW_MPJPE2D_{part}"] = float(np.mean(values))
        if "DTW_MPJPE2D_lhand" in out and "DTW_MPJPE2D_rhand" in out:
            out["DTW_MPJPE2D_hand"] = (out["DTW_MPJPE2D_lhand"] + out["DTW_MPJPE2D_rhand"]) / 2
        if judge is not None:
            out["bt_bleu4_gt_pose"] = translation_scores(refs, gt_hyps, lang)["bleu4"]
    return out, samples
