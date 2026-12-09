"""Pose/text data for the SignFLIP reproduction.

Keypoint subset, normalisation and padding follow Uni-Sign (datasets.py:
load_part_kp / crop_scale / Base_Dataset.collate_fn, commit 4c1cac1). The paper
only states "133 keypoints -> 69 (21 per hand, 9 body, 18 face)" (Sec. 3.1), so
the index lists, the 0.3 confidence threshold and the crop normalisation are a
REPRODUCTION ASSUMPTION taken from Uni-Sign.
"""
import gzip
import hashlib
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset

PART_ORDER = ("body", "left", "right", "face_all")
PART_JOINTS = {"body": 9, "left": 21, "right": 21, "face_all": 18}
NUM_JOINTS = 69

BODY_IDX = [0] + list(range(3, 11))
LEFT_IDX = list(range(91, 112))
RIGHT_IDX = list(range(112, 133))
FACE_IDX = list(range(23, 40))[::2] + list(range(83, 91)) + [53]
CONF_THR = 0.3

# body part positions: 0 nose, 1/2 ears, 3/4 shoulders, 5/6 elbows, 7/8 wrists
BODY_LWRIST, BODY_RWRIST, BODY_NOSE = 7, 8, 0

# data root laid out like the Uni-Sign repository (data/, dataset/); override with SIGNFLIP_DATA_ROOT
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Uni-Sign")
UNISIGN_ROOT = os.environ.get("SIGNFLIP_DATA_ROOT", _DEFAULT_ROOT)   # default: a Uni-Sign checkout next to this repo

DATASETS = {
    "CSL_Daily": {
        "lang": "Chinese",
        "labels": "data/CSL_Daily/labels.{split}",
        "pose": "dataset/CSL_Daily/pose_format",
        "splits": ("train", "dev", "test"),
    },
    "How2Sign": {
        "lang": "English",
        "labels": "data/How2Sign/labels.{split}",
        "pose": "data/How2Sign/{split}-pose-rtmpose-192",
        "splits": ("train", "test"),  # no official val labels on this machine
    },
    "OpenASL": {
        "lang": "English",
        "labels": "data/OpenASL/labels.{split}",
        "pose": "data/OpenASL/pose-rtmpose-192",
        "splits": ("train", "dev", "test"),
    },
}

# How2Sign has no dev labels locally. For model selection only, a deterministic
# slice of TRAIN videos is held out (never the test set).
H2S_HELDOUT_MOD = 40  # ~2.5 % of source videos


def _h2s_video_id(name):
    return name[:11]


def _is_h2s_heldout(name):
    digest = hashlib.md5(_h2s_video_id(name).encode()).hexdigest()
    return int(digest, 16) % H2S_HELDOUT_MOD == 0


def crop_scale(body, thr=CONF_THR):
    """Uni-Sign crop_scale: square crop of confident body joints -> [-1, 1]."""
    valid = body[body[..., 2] > thr][:, :2]
    if len(valid) < 4:
        return np.zeros_like(body), 0.0
    xmin, xmax = valid[:, 0].min(), valid[:, 0].max()
    ymin, ymax = valid[:, 1].min(), valid[:, 1].max()
    scale = max(xmax - xmin, ymax - ymin)
    if scale == 0:
        return np.zeros_like(body), 0.0
    xs = (xmin + xmax - scale) / 2
    ys = (ymin + ymax - scale) / 2
    out = body.copy()
    out[..., :2] = ((body[..., :2] - [xs, ys]) / scale - 0.5) * 2
    out = np.clip(out, -1, 1)
    out[out[..., 2] <= thr] = 0
    return out, float(scale)


def parts_from_keypoints(kp, sc, thr=CONF_THR):
    """kp [T,133,2], sc [T,133] -> dict part -> float32 [T,V,3] (x, y, conf).

    body: crop-normalised absolute coordinates. hands: relative to the hand
    root keypoint, divided by the body scale. face: relative to keypoint 53.
    """
    body = np.concatenate([kp[:, BODY_IDX], sc[:, BODY_IDX, None]], axis=-1)
    body, scale = crop_scale(body, thr)
    out = {"body": body}
    for part, idx, root in (("left", LEFT_IDX, 0), ("right", RIGHT_IDX, 0),
                            ("face_all", FACE_IDX, -1)):
        xy = kp[:, idx] - kp[:, idx[root]][:, None]
        res = np.concatenate([xy, sc[:, idx, None]], axis=-1)
        if scale == 0:
            res = np.zeros_like(res)
        else:
            res[..., :2] = res[..., :2] / scale
            res = np.clip(res, -1, 1)
            res[res[..., 2] <= thr] = 0
        out[part] = res
    return {k: torch.from_numpy(v.astype(np.float32)) for k, v in out.items()}


def parts_to_abs(parts):
    """Part dict [...,T,V,2or3] -> absolute crop-normalised joints [...,T,69,2].

    hand_abs = body wrist + 2 * hand_rel (the body crop maps scale to 2 units),
    face_abs = body nose + 2 * face_rel. The hand root and the body wrist are
    two separate detections, so this is an approximation that is applied
    identically to ground truth and prediction.
    """
    body = parts["body"][..., :2]
    left = body[..., BODY_LWRIST:BODY_LWRIST + 1, :] + 2 * parts["left"][..., :2]
    right = body[..., BODY_RWRIST:BODY_RWRIST + 1, :] + 2 * parts["right"][..., :2]
    face = body[..., BODY_NOSE:BODY_NOSE + 1, :] + 2 * parts["face_all"][..., :2]
    return torch.cat([body, left, right, face], dim=-2)


def parts_conf(parts):
    return torch.cat([parts[p][..., 2] for p in PART_ORDER], dim=-1)


def load_labels(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


class SignPoseTextDataset(Dataset):
    """One (pose, sentence) pair per item.

    split: train | dev | test | heldout (How2Sign only: train minus/only the
    held-out videos). sample_mode: 'random' = Uni-Sign's sorted random frame
    subset when a clip exceeds max_length; 'uniform' = deterministic linspace.
    """

    def __init__(self, dataset, split, max_length=256, sample_mode="uniform",
                 limit=0, root=UNISIGN_ROOT, seed=0):
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset}")
        spec = DATASETS[dataset]
        self.dataset, self.split, self.lang = dataset, split, spec["lang"]
        self.max_length, self.sample_mode = max_length, sample_mode

        file_split = split
        if dataset == "How2Sign" and split in ("heldout", "dev"):
            file_split = "train"
        if file_split not in spec["splits"]:
            raise ValueError(f"{dataset} has no '{split}' split on this machine")
        raw = load_labels(os.path.join(root, spec["labels"].format(split=file_split)))
        self.pose_dir = os.path.join(root, spec["pose"].format(split=file_split))

        keys = list(raw.keys())
        if dataset == "How2Sign" and file_split == "train":
            held = [k for k in keys if _is_h2s_heldout(raw[k]["name"])]
            held_set = set(held)
            keys = held if split in ("heldout", "dev") else [k for k in keys if k not in held_set]
        self.items = [raw[k] for k in keys]
        if limit:
            rng = random.Random(seed)
            order = list(range(len(self.items)))
            rng.shuffle(order)
            self.items = [self.items[i] for i in sorted(order[:limit])]

    def __len__(self):
        return len(self.items)

    def _frame_indices(self, duration):
        if duration <= self.max_length:
            return np.arange(duration)
        if self.sample_mode == "random":
            return np.array(sorted(random.sample(range(duration), k=self.max_length)))
        return np.linspace(0, duration - 1, self.max_length).round().astype(int)

    def __getitem__(self, index):
        sample = self.items[index]
        path = os.path.join(self.pose_dir, sample["video_path"].replace(".mp4", ".pkl"))
        with open(path, "rb") as f:
            pose = pickle.load(f)
        kp = np.asarray(pose["keypoints"], dtype=np.float64)[:, 0]
        sc = np.asarray(pose["scores"], dtype=np.float64)[:, 0]
        if "start" in pose:
            start, end = int(pose["start"]), int(pose["end"])
            assert start < end
        else:
            start, end = 0, len(sc)
        idx = self._frame_indices(end - start) + start
        parts = parts_from_keypoints(kp[idx], sc[idx])
        return {"name": sample["name"], "text": sample["text"], "parts": parts,
                "lang": self.lang, "dataset": self.dataset}


def collate(batch):
    """Pad to the batch max length by repeating the last frame (Uni-Sign)."""
    lengths = torch.tensor([len(b["parts"]["body"]) for b in batch])
    max_len = int(lengths.max())
    parts = {}
    for part in PART_ORDER:
        seqs = []
        for b in batch:
            x = b["parts"][part]
            pad = x[-1:].expand(max_len - len(x), -1, -1)
            seqs.append(torch.cat([x, pad], dim=0))
        parts[part] = torch.stack(seqs)
    frame_valid = torch.arange(max_len)[None] < lengths[:, None]
    return {
        "parts": parts,                 # part -> [B,T,V,3]
        "frame_valid": frame_valid,     # [B,T] bool
        "lengths": lengths,             # [B]
        "texts": [b["text"] for b in batch],
        "names": [b["name"] for b in batch],
        "langs": [b["lang"] for b in batch],
        "datasets": [b["dataset"] for b in batch],
    }


def to_device(batch, device):
    out = dict(batch)
    out["parts"] = {k: v.to(device, non_blocking=True) for k, v in batch["parts"].items()}
    out["frame_valid"] = batch["frame_valid"].to(device)
    out["lengths"] = batch["lengths"].to(device)
    return out


def build_dataset(names, split, **kw):
    """names: 'How2Sign' or 'OpenASL+How2Sign' (concatenation)."""
    sets = [SignPoseTextDataset(n, split, **kw) for n in names.split("+")]
    return sets[0] if len(sets) == 1 else torch.utils.data.ConcatDataset(sets)
