#!/bin/bash
# Stage-1 variants on the 32-clip subset: what makes hands/face reconstruct?  usage: s1_variants.sh <gpu> <name> <steps_epochs> [--set ...]
cd /home/student/hwu/Workplace/SignFLIP
OUT=/data/hwu/SignFLIP_repo/out/s1_variants/$2
gpu=$1; name=$2; ep=$3; shift 3
CUDA_VISIBLE_DEVICES=$gpu python -u train.py --stage 1 --train_data How2Sign --limit 32 --overfit --num_workers 4 \
  --batch_size 4 --epochs $ep --log_every 400 --eval_every $ep --output_dir $OUT "$@" > $OUT.log 2>&1
CUDA_VISIBLE_DEVICES=$gpu python -u tools/dev/diag_parts.py $OUT/last.pth --out $OUT/vis --clips 0 2>&1 | grep -A12 "part-space" > $OUT.parts.txt
echo "[$name] done"
