# SignFLIP reproduction (unofficial)

An independent re-implementation of *SignFLIP: A Unified Model for Sign Language
Translation and Generation via Stage-wise Alignment at Scale* (Findings of EMNLP 2026,
<https://aclanthology.org/2026.findings-emnlp.828/>).

**This is not the authors' code, and it has not reproduced any number from the paper.**
No verified official code was found when this was written. The implementation follows
the paper's text literally and adds nothing the paper does not describe. Where the paper
leaves out something that is needed to run (keypoint indices, pooling, the length loss,
...), the choice is tagged `[ASSUME]` in the code and configs and listed in
`REPRODUCTION.md` (section 1.5).

## What is here

| Path | Content |
|---|---|
| `REPRODUCTION.md` | Specification table (paper setting, source, implementation, gap), data/environment audit, phase plan, every command that was actually run and its result (Chinese) |
| `document/PROGRESS.md` | Current status (Chinese) |
| `signflip/model.py` | Pose encoder/decoder, NAR generator, the three stage losses |
| `signflip/data.py` | 69-keypoint pipeline and datasets (CSL-Daily, How2Sign, OpenASL) |
| `signflip/engine.py`, `signflip/metrics.py` | Evaluation loops, BLEU/ROUGE, DTW |
| `train.py` | One entry point for Stage 1/2/3, single GPU or `torchrun` |
| `evaluate.py` | Translation, generation and back-translation evaluation |
| `configs/` | Per-stage settings, paper values and assumptions marked |
| `tools/smoke_test.py` | End-to-end checks on a handful of real samples |
| `tools/run_reduced_csl.sh` | Short three-stage run on CSL-Daily (not the paper's schedule) |

## Data and weights

Nothing is downloaded by this code. It expects RTMPose keypoints and label files laid
out as in the Uni-Sign repository (`data/`, `dataset/`) and a local mT5-Base:

```bash
export SIGNFLIP_DATA_ROOT=/path/to/Uni-Sign        # holds data/ and dataset/
export SIGNFLIP_MT5=/path/to/mt5-base
```

## Quick start

```bash
python tools/smoke_test.py --dataset How2Sign --out /tmp/smoke --device cuda
python train.py --stage 1 --train_data CSL_Daily --eval_data CSL_Daily --eval_split dev --output_dir out/stage1
python train.py --stage 2 --init_from out/stage1/best.pth --train_data CSL_Daily --eval_data CSL_Daily --eval_split dev --output_dir out/stage2
python train.py --stage 3 --init_from out/stage2/best.pth --teacher_ckpt out/stage1/best.pth \
    --judge_ckpt out/stage2/best.pth --train_data CSL_Daily --eval_data CSL_Daily --eval_split dev --output_dir out/stage3
python evaluate.py --task slt --ckpt out/stage2/best.pth --dataset CSL_Daily --split test
```

Multi-GPU: `torchrun --nproc_per_node N train.py ...`; `batch_size` is the global batch.

## Code taken from other projects

- `signflip/stgcn_layers/` is copied from Uni-Sign (<https://github.com/ZechengLi19/Uni-Sign>);
  the keypoint selection and normalisation in `signflip/data.py`, the distributed helpers in
  `signflip/dist.py` and the BLEU/ROUGE protocol follow the same project.
- `signflip/pose2d_metrics.py` follows the DTW-MPJPE2D protocol of SOKE / MoMADiff.
