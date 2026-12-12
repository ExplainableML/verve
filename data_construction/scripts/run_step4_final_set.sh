#!/bin/bash
# =============================================================================
# Final training set: difficulty filter, 2:1 positive-to-negative cut, plain / OPSV prompts.
#
#   WORK_DIR=/data/verve_work IMAGE_DIR=/data/ZwZ-RL-VQA/images \
#   OUTPUT_PREFIX=/data/VERVE-Data/train_s57 \
#   bash scripts/run_step4_final_set.sh
#
#   difficulty scan   the base model (Qwen3-VL-8B) answers every row 8 times
#                     (N_SHARDS workers, one per GPU)
#   pool              keep the rows it neither always solves nor (positives) never solves,
#                     attach the golden verification Q&As
#   downscale         re-encode the largest relative-position images into
#                     IMAGE_DIR/images_ds13/
#   training set      all pool positives + half as many negatives, written once per mode
#
# Reads   WORK_DIR/qa_pairs.parquet, WORK_DIR/checks.parquet
# Writes  <OUTPUT_PREFIX>_plain.parquet, <OUTPUT_PREFIX>_opsv.parquet
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
: "${IMAGE_DIR:?set IMAGE_DIR (directory the images column is relative to)}"
export IMAGE_DIR
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${WORK_DIR}/verve_train}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"

W="${WORK_DIR}"

echo "==================== step4_difficulty_scan (${N_SHARDS} workers) ===================="
pids=()
for K in $(seq 0 $(( N_SHARDS - 1 ))); do
    env CUDA_VISIBLE_DEVICES="${K}" TP_SIZE=1 N_SHARDS="${N_SHARDS}" SHARD_ID="${K}" \
        INPUT_FILE="${W}/qa_pairs.parquet" OUTPUT_FILE="${W}/pass_rates.parquet" \
        MODEL_NAME="${BASE_MODEL}" N_ROLLOUTS=8 TEMPERATURE=1.0 TOP_P=1.0 REASONING=1 \
        GPU_MEMORY_UTILIZATION=0.9 \
        python step4_difficulty_scan.py > "${LOG_DIR}/step4_difficulty_scan_shard${K}.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "${pid}" || rc=$?; done
if (( rc != 0 )); then
    echo "a scan worker failed; see ${LOG_DIR}/step4_difficulty_scan_shard*.log" >&2
    exit "${rc}"
fi

if (( N_SHARDS > 1 )); then
    PASS_RATE_FILES=""
    for K in $(seq 0 $(( N_SHARDS - 1 ))); do
        PASS_RATE_FILES+="${PASS_RATE_FILES:+,}${W}/pass_rates_shard${K}of${N_SHARDS}.parquet"
    done
else
    PASS_RATE_FILES="${W}/pass_rates.parquet"
fi

stage step4_build_pool env \
    INPUT_FILE="${W}/qa_pairs.parquet" PASS_RATE_FILES="${PASS_RATE_FILES}" \
    CHECKS_FILE="${W}/checks.parquet" OUTPUT_FILE="${W}/pool_raw.parquet" \
    python step4_build_pool.py

stage step4_downscale_images env \
    INPUT_FILE="${W}/pool_raw.parquet" OUTPUT_FILE="${W}/pool.parquet" \
    python step4_downscale_images.py

stage step4_build_training_set env \
    INPUT_FILE="${W}/pool.parquet" OUTPUT_PREFIX="${OUTPUT_PREFIX}" RATIO=2to1 \
    python step4_build_training_set.py

echo "Final training set: ${OUTPUT_PREFIX}_plain.parquet, ${OUTPUT_PREFIX}_opsv.parquet"
