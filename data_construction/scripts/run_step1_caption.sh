#!/bin/bash
# =============================================================================
# Step 1: dense captioning.
#
#   WORK_DIR=/data/verve_work \
#   ZWZ_TRAIN_PARQUET=/data/ZwZ-RL-VQA/train.parquet \
#   IMAGE_DIR=/data/ZwZ-RL-VQA/images \
#   ORIGINAL_IMAGE_DIR=/data/ZwZ-RL-VQA/original_images \
#   bash scripts/run_step1_caption.sh
#
# Writes  WORK_DIR/questions.parquet   (question / answer text split out, CPU)
#         WORK_DIR/captions.parquet    (regional + global captions, Qwen3.5-27B)
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
: "${ZWZ_TRAIN_PARQUET:?set ZWZ_TRAIN_PARQUET to the ZwZ-RL training parquet}"
: "${IMAGE_DIR:?set IMAGE_DIR (directory the images column is relative to)}"
: "${ORIGINAL_IMAGE_DIR:?set ORIGINAL_IMAGE_DIR (directory the original_images column is relative to)}"
export IMAGE_DIR ORIGINAL_IMAGE_DIR

stage prepare_questions env \
    INPUT_FILE="${ZWZ_TRAIN_PARQUET}" OUTPUT_FILE="${WORK_DIR}/questions.parquet" \
    python prepare_questions.py

stage step1_caption env \
    INPUT_FILE="${WORK_DIR}/questions.parquet" OUTPUT_FILE="${WORK_DIR}/captions.parquet" \
    MODEL_NAME="${PERCEIVER}" ENABLE_THINKING=0 \
    BATCH_SIZE=64 MAX_NUM_SEQS=64 MAX_MODEL_LEN=8192 \
    python step1_caption.py

echo "Step 1 done: ${WORK_DIR}/captions.parquet"
