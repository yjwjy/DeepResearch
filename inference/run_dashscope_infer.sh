#!/bin/bash

# =============================================================================
# run_dashscope_infer.sh
# Uses DashScope API instead of local vLLM servers.
# All server startup is skipped; run_multi_react.py calls the API directly.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/../.env"

if [ ! -f "$ENV_FILE" ]; then
    echo "Error: .env file not found at $ENV_FILE"
    echo "Please copy .env.example to .env and configure your settings:"
    echo "  cp .env.example .env"
    exit 1
fi

echo "Loading environment variables from .env file..."
set -a
source "$ENV_FILE"
set +a

# Validate required variables
if [ -z "$DASHSCOPE_API_KEY" ] || [ "$DASHSCOPE_API_KEY" = "your_key" ]; then
    echo "Error: DASHSCOPE_API_KEY not configured in .env file"
    exit 1
fi

if [ -z "$DASHSCOPE_BASE_URL" ] || [ "$DASHSCOPE_BASE_URL" = "your_api_base" ]; then
    echo "Error: DASHSCOPE_BASE_URL not configured in .env file"
    exit 1
fi

echo "DASHSCOPE_BASE_URL : $DASHSCOPE_BASE_URL"
echo "DASHSCOPE_MODEL_NAME: ${DASHSCOPE_MODEL_NAME:-qwen3.6-plus}"
echo "DATASET            : ${DATASET:-eval_data/browsecomp_testset_sampled.csv}"
echo "OUTPUT_PATH        : ${OUTPUT_PATH:-./outputs}"
echo "MAX_WORKERS        : ${MAX_WORKERS:-4}"
echo "TEMPERATURE        : ${TEMPERATURE:-0.6}"
echo "PRESENCE_PENALTY   : ${PRESENCE_PENALTY:-1.1}"
echo "ROLLOUT_COUNT      : ${ROLLOUT_COUNT:-1}"

# Default model name if not set
export DASHSCOPE_MODEL_NAME="${DASHSCOPE_MODEL_NAME:-qwen3.6-plus}"

echo ""
echo "=============================================="
echo "Starting inference with DashScope API"
echo "=============================================="

cd "$(dirname -- "${BASH_SOURCE[0]}")"

python -u run_multi_react.py \
    --dataset "${DATASET:-eval_data/browsecomp_testset_sampled.csv}" \
    --output "${OUTPUT_PATH:-./outputs}" \
    --max_workers "${MAX_WORKERS:-4}" \
    --model "${DASHSCOPE_MODEL_NAME}" \
    --temperature "${TEMPERATURE:-0.6}" \
    --presence_penalty "${PRESENCE_PENALTY:-1.1}" \
    --total_splits "${WORLD_SIZE:-1}" \
    --worker_split "$((${RANK:-0} + 1))" \
    --roll_out_count "${ROLLOUT_COUNT:-1}"
