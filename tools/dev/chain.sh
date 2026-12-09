#!/bin/bash
# Small-sample (32 How2Sign clips) chain. GPU 3 only, hard 8 GB cap; Stage 2 on CPU.
cd /home/student/hwu/Workplace/SignFLIP
OUT=/data/hwu/SignFLIP_repo/out/overfit_h2s32_v2
PY=/home/student/hwu/miniconda3/envs/Uni-Sign/bin/python
S=/tmp/claude-1693400495/s/802186841246/scratchpad
COMMON="--train_data How2Sign --limit 32 --overfit --num_workers 4"
mkdir -p $OUT
gpu_ok() { used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 3); [ "$used" -lt 33000 ]; }

gpu_ok || { echo "GPU 3 busy, abort"; exit 1; }
CUDA_VISIBLE_DEVICES=3 $PY -u train.py --stage 1 --gpu_mem_fraction 0.18 $COMMON --batch_size 4 --epochs 200 \
  --log_every 200 --eval_every 200 --output_dir $OUT/stage1 > $OUT/stage1.log 2>&1
echo "[stage1 done] $(tail -1 $OUT/stage1.log | cut -c1-120)"
CUDA_VISIBLE_DEVICES=3 $PY $S/diag_s1.py $OUT/stage1/last.pth 2>&1 | grep SmoothL1

# Stage 2 on CPU (whole mT5 does not fit beside the other GPU jobs)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=48 $PY -u train.py --stage 2 --device cpu --init_from $OUT/stage1/last.pth $COMMON \
  --batch_size 8 --epochs 150 --log_every 20 --eval_every 150 --output_dir $OUT/stage2 > $OUT/stage2.log 2>&1 &
S2=$!

# Stage 3 straight from Stage 1 ("w/o SLT" variant) while Stage 2 runs
if gpu_ok; then
CUDA_VISIBLE_DEVICES=3 $PY -u train.py --stage 3 --gpu_mem_fraction 0.18 --init_from $OUT/stage1/last.pth --teacher_ckpt $OUT/stage1/last.pth \
  $COMMON --batch_size 4 --epochs 150 --log_every 200 --eval_every 150 --output_dir $OUT/stage3_from_stage1 > $OUT/stage3_from_stage1.log 2>&1
echo "[stage3_from_stage1 done] $(tail -1 $OUT/stage3_from_stage1.log | cut -c1-120)"
CUDA_VISIBLE_DEVICES=3 $PY $S/diag_s3.py $OUT/stage3_from_stage1/last.pth 2>&1 | grep -v "Warn\|pkg_res\|accelerator\|fget"
for i in 0 5; do CUDA_VISIBLE_DEVICES=3 $PY tools/visualize_pose.py --dataset How2Sign --split train --limit 32 --index $i \
  --ckpt $OUT/stage3_from_stage1/last.pth --device cuda --out $OUT/gen_from_stage1_$i.png 2>&1 | tail -1; done
fi

wait $S2
echo "[stage2 done] $(tail -1 $OUT/stage2.log | cut -c1-120)"
grep '"eval"' $OUT/stage2/log.jsonl | cut -c1-200

# proper chain: Stage 3 from Stage 2, Stage-1 teacher, Stage-2 judge
if gpu_ok; then
CUDA_VISIBLE_DEVICES=3 $PY -u train.py --stage 3 --gpu_mem_fraction 0.23 --init_from $OUT/stage2/last.pth --teacher_ckpt $OUT/stage1/last.pth \
  --judge_ckpt $OUT/stage2/last.pth $COMMON --batch_size 4 --epochs 150 --log_every 200 --eval_every 150 \
  --output_dir $OUT/stage3 > $OUT/stage3.log 2>&1
echo "[stage3 done] $(tail -1 $OUT/stage3.log | cut -c1-120)"
grep '"eval"' $OUT/stage3/log.jsonl
CUDA_VISIBLE_DEVICES=3 $PY evaluate.py --task slt --ckpt $OUT/stage3/last.pth --dataset How2Sign --split train --limit 32 \
  --batch_size 4 --gpu_mem_fraction 0.18 --out $OUT/slt_after_stage3.json 2>&1 | grep -A3 '"bleu1"'
else echo "GPU 3 busy, skipped Stage 3 from Stage 2"; fi
echo CHAIN_FINISHED
