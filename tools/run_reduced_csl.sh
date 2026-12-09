#!/bin/bash
# Reduced-scale three-stage run on CSL-Daily with two GPUs (DDP).
# NOT the paper's schedule: no CSL-News pre-training, 3/6/6 epochs instead of 20/50/50,
# global batch 64 instead of 256/128/64, bf16 autocast. It checks that the whole
# pipeline trains and evaluates end to end on real GPUs; its numbers are not a reproduction.
#   usage: tools/run_reduced_csl.sh <output_dir> [gpu list, default 0,1]
set -u
cd "$(dirname "$0")/.."
OUT=$1
export CUDA_VISIBLE_DEVICES=${2:-0,1}
NP=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
mkdir -p $OUT
RUN="torchrun --nproc_per_node $NP train.py --train_data CSL_Daily --eval_data CSL_Daily --eval_split dev --amp bf16 --batch_size 64 --num_workers 8 --log_every 50"

# Stage 1, interrupted after the first epoch on purpose and restarted: exercises resume under DDP
$RUN --stage 1 --epochs 3 --eval_limit 200 --exit_after_epoch 0 --output_dir $OUT/stage1 > $OUT/stage1.log 2>&1 || { echo "stage1 (first part) failed"; exit 1; }
$RUN --stage 1 --epochs 3 --eval_limit 200 --output_dir $OUT/stage1 >> $OUT/stage1.log 2>&1 || { echo "stage1 failed"; exit 1; }
echo "[stage1 done]"

$RUN --stage 2 --epochs 6 --eval_every 2 --init_from $OUT/stage1/last.pth --output_dir $OUT/stage2 > $OUT/stage2.log 2>&1 || { echo "stage2 failed"; exit 1; }
echo "[stage2 done]"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} python evaluate.py --task slt --ckpt $OUT/stage2/best.pth --dataset CSL_Daily --split test \
  --amp bf16 --out $OUT/slt_test.json > $OUT/slt_test.log 2>&1 || { echo "slt test failed"; exit 1; }

$RUN --stage 3 --epochs 6 --eval_every 2 --eval_limit 200 --init_from $OUT/stage2/best.pth --teacher_ckpt $OUT/stage1/last.pth \
  --judge_ckpt $OUT/stage2/best.pth --output_dir $OUT/stage3 > $OUT/stage3.log 2>&1 || { echo "stage3 failed"; exit 1; }
echo "[stage3 done]"
G=${CUDA_VISIBLE_DEVICES%%,*}
CUDA_VISIBLE_DEVICES=$G python evaluate.py --task slg --ckpt $OUT/stage3/last.pth --judge_ckpt $OUT/stage2/best.pth --dataset CSL_Daily --split test \
  --amp bf16 --out $OUT/slg_test_predlen.json > $OUT/slg_test_predlen.log 2>&1 || { echo "slg test failed"; exit 1; }
CUDA_VISIBLE_DEVICES=$G python evaluate.py --task slg --ckpt $OUT/stage3/last.pth --judge_ckpt $OUT/stage2/best.pth --dataset CSL_Daily --split test \
  --amp bf16 --gt_length --out $OUT/slg_test_gtlen.json > $OUT/slg_test_gtlen.log 2>&1 || { echo "slg test (oracle length) failed"; exit 1; }
CUDA_VISIBLE_DEVICES=$G python evaluate.py --task slt --ckpt $OUT/stage3/last.pth --dataset CSL_Daily --split test \
  --amp bf16 --out $OUT/slt_test_after_stage3.json > $OUT/slt_test_after_stage3.log 2>&1 || { echo "slt-after-stage3 failed"; exit 1; }
echo REDUCED_RUN_FINISHED
