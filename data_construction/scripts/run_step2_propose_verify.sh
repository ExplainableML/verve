#!/bin/bash
# =============================================================================
# Step 2: the propose-verify loop.
#
#   WORK_DIR=/data/verve_work bash scripts/run_step2_propose_verify.sh
#
#   propose           GPT-OSS-120B edits one premise of every question
#   round 1..ROUNDS   GPT-OSS-120B writes a binary verification question for the edit,
#                     Qwen3.5-27B answers it on the image; a "Yes" rejects the edit and the
#                     proposer re-proposes with the verifier's feedback. Round r > 1 only
#                     re-checks the rows re-proposed in round r-1.
#   merge             the last version of every row -> WORK_DIR/negatives.parquet
#
#   ROUNDS=3      number of verification rounds
#
# Reads   WORK_DIR/captions.parquet
# Writes  WORK_DIR/negatives.parquet (+ negatives_stats.md, the per-round counts)
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ROUNDS="${ROUNDS:-3}"

W="${WORK_DIR}"
proposer_env=(MODEL_NAME="${PROPOSER}" REASONING_LEVEL=medium BATCH_SIZE=256 MAX_NUM_SEQS=64 MAX_MODEL_LEN=12288)

# ----------------------------- propose ---------------------------------------
stage step2_propose env "${proposer_env[@]}" \
    INPUT_FILE="${W}/captions.parquet" OUTPUT_FILE="${W}/proposals_raw.parquet" \
    CAPTION_MODE=both MAX_OUTPUT_TOKENS=3072 \
    python step2_propose.py

stage step2_leakage_refine env "${proposer_env[@]}" \
    INPUT_FILE="${W}/proposals_raw.parquet" OUTPUT_FILE="${W}/proposals.parquet" \
    python step2_leakage_refine.py

# ----------------------------- verify / re-propose ---------------------------
ROUND_IN="${W}/proposals.parquet"
ROUND_OUTS=()
for R in $(seq 1 "${ROUNDS}"); do
    P="${W}/round${R}"
    if (( R > 1 )); then
        stage "round${R}_prep" env \
            INPUT_FILE="${ROUND_OUTS[-1]}" OUTPUT_FILE="${P}_input.parquet" \
            python step2_loop_prep.py
        ROUND_IN="${P}_input.parquet"
    fi

    stage "round${R}_verify_question" env "${proposer_env[@]}" \
        INPUT_FILE="${ROUND_IN}" OUTPUT_FILE="${P}_verify_question.parquet" \
        MAX_OUTPUT_TOKENS=2048 \
        python step2_verify_question.py

    stage "round${R}_verify_answer" env \
        INPUT_FILE="${P}_verify_question.parquet" OUTPUT_FILE="${P}_verify_answer.parquet" \
        MODEL_NAME="${PERCEIVER}" ENABLE_THINKING=0 \
        BATCH_SIZE=64 MAX_NUM_SEQS=64 MAX_MODEL_LEN=8192 MAX_TOKENS=512 \
        python step2_verify_answer.py

    stage "round${R}_repropose" env "${proposer_env[@]}" \
        INPUT_FILE="${P}_verify_answer.parquet" OUTPUT_FILE="${P}_reproposed.parquet" \
        python step2_repropose.py
    ROUND_OUTS+=("${P}_reproposed.parquet")
done

# ----------------------------- merge -----------------------------------------
LATER=("${ROUND_OUTS[@]:1}")
stage step2_loop_merge env \
    BASE_FILE="${ROUND_OUTS[0]}" ITER_FILES="$(IFS=,; echo "${LATER[*]}")" \
    OUTPUT_FILE="${W}/negatives.parquet" STATS_FILE="${W}/negatives_stats.md" \
    python step2_loop_merge.py

echo "Step 2 done: ${W}/negatives.parquet"
