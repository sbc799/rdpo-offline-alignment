#!/usr/bin/env bash
set -euo pipefail

export USE_TF=0
export USE_FLAX=0
export TRANSFORMERS_NO_TF=1
export TF_CPP_MIN_LOG_LEVEL=3

CONFIG="${1:-configs/experiment.yaml}"
TASKS="${2:-}"

TASK_ARG=()
if [[ -n "${TASKS}" ]]; then
  TASK_ARG=(--tasks "${TASKS}")
fi

python scripts/evaluate_lm_eval.py --config "${CONFIG}" --model_name sft "${TASK_ARG[@]}"
python scripts/evaluate_lm_eval.py --config "${CONFIG}" --model_name dpo --adapter_path outputs/adapters/dpo/final "${TASK_ARG[@]}"
python scripts/evaluate_lm_eval.py --config "${CONFIG}" --model_name simpo --adapter_path outputs/adapters/simpo/final "${TASK_ARG[@]}"
python scripts/evaluate_lm_eval.py --config "${CONFIG}" --model_name rdpo --adapter_path outputs/adapters/rdpo/final "${TASK_ARG[@]}"
