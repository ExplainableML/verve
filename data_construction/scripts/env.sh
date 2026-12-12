# Shared settings of the data-construction launchers. Sourced by run_step*.sh, not executed.
#
# Required:
#   WORK_DIR            directory for every intermediate parquet and the logs
# Optional:
#   TP_SIZE             tensor parallelism of the single-process stages (default 2)
#   N_SHARDS            workers of the data-parallel stages, one per GPU 0..N_SHARDS-1 (default 4)
#   HF_HOME             Hugging Face cache holding the models

: "${WORK_DIR:?set WORK_DIR to a directory for the intermediate files}"

export TP_SIZE="${TP_SIZE:-2}"
export N_SHARDS="${N_SHARDS:-4}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${WORK_DIR}/logs"
mkdir -p "${WORK_DIR}" "${LOG_DIR}"
cd "${CODE_DIR}"

PROPOSER=openai/gpt-oss-120b      # proposer and annotator (text-only)
PERCEIVER=Qwen/Qwen3.5-27B        # captioner and verifier

# stage <name> <command...>: run one stage, logging to LOG_DIR/<name>.log
stage() {
    local name="$1"; shift
    echo "==================== ${name} ===================="
    local t0; t0=$(date +%s)
    "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
    echo ">>> ${name} took $(( $(date +%s) - t0 ))s"
}
