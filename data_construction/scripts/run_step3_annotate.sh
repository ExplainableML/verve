#!/bin/bash
# =============================================================================
# Step 3: ground-truth annotation (GPT-OSS-120B, text-only).
#
#   WORK_DIR=/data/verve_work bash scripts/run_step3_annotate.sh
#
#   3a  answers: a premise-denial option for every question, then the multiple-choice rows
#   3b  golden verification Q&As: decompose every question into atomic binary checks,
#       audit the labels of the negative questions (N_SHARDS workers, one per GPU), flatten
#
# Reads   WORK_DIR/negatives.parquet
# Writes  WORK_DIR/qa_pairs.parquet   two rows (positive, negative) per kept pair
#         WORK_DIR/checks.parquet     one row per golden check
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

W="${WORK_DIR}"
annotator_env=(MODEL_NAME="${PROPOSER}" REASONING_LEVEL=medium)

# ----------------------------- 3a: answers -----------------------------------
stage step3a_denial_options env "${annotator_env[@]}" \
    INPUT_FILE="${W}/negatives.parquet" OUTPUT_FILE="${W}/denial_options.parquet" \
    python step3a_denial_options.py

stage step3a_assemble_mcq env \
    INPUT_FILE="${W}/denial_options.parquet" OUTPUT_FILE="${W}/qa_pairs.parquet" \
    python step3a_assemble_mcq.py

# ----------------------------- 3b: golden checks -----------------------------
stage step3b_decompose env "${annotator_env[@]}" \
    INPUT_FILE="${W}/denial_options.parquet" KEPT_FILE="${W}/qa_pairs.parquet" \
    OUTPUT_FILE="${W}/checks_raw.parquet" \
    python step3b_decompose.py

echo "==================== step3b_audit_labels (${N_SHARDS} workers) ===================="
pids=()
for K in $(seq 0 $(( N_SHARDS - 1 ))); do
    env "${annotator_env[@]}" CUDA_VISIBLE_DEVICES="${K}" TP_SIZE=1 \
        N_SHARDS="${N_SHARDS}" SHARD_ID="${K}" AUDIT_SCOPE=all \
        INPUT_FILE="${W}/checks_raw.parquet" ANNOTATION_FILE="${W}/negatives.parquet" \
        OUTPUT_FILE="${W}/checks_audit.parquet" \
        MAX_NUM_SEQS=128 RETRY=invalid,parse_failed \
        python step3b_audit_labels.py > "${LOG_DIR}/step3b_audit_labels_shard${K}.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "${pid}" || rc=$?; done
if (( rc != 0 )); then
    echo "an audit worker failed; see ${LOG_DIR}/step3b_audit_labels_shard*.log" >&2
    exit "${rc}"
fi

if (( N_SHARDS > 1 )); then
    SHARDS=()
    for K in $(seq 0 $(( N_SHARDS - 1 ))); do
        SHARDS+=("${W}/checks_audit_shard${K}of${N_SHARDS}.parquet")
    done
    stage step3b_merge_shards env OUTPUT_FILE="${W}/checks_audit.parquet" \
        python step3b_merge_shards.py "${SHARDS[@]}"
fi

stage step3b_finalize_checks env \
    INPUT_FILE="${W}/checks_raw.parquet" AUDIT_FILE="${W}/checks_audit.parquet" \
    OUTPUT_FILE="${W}/checks.parquet" \
    python step3b_finalize_checks.py

echo "Step 3 done: ${W}/qa_pairs.parquet, ${W}/checks.parquet"
