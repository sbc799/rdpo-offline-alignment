#!/usr/bin/env bash
set -euo pipefail

export USE_TF=0
export USE_FLAX=0
export TRANSFORMERS_NO_TF=1
export TF_CPP_MIN_LOG_LEVEL=3

CONFIG="${1:-configs/experiment.yaml}"

python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name sft
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name dpo --adapter_path outputs/adapters/dpo/final
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name simpo --adapter_path outputs/adapters/simpo/final
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name rdpo --adapter_path outputs/adapters/rdpo/final
