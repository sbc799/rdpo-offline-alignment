#!/usr/bin/env bash
set -euo pipefail

export USE_TF=0
export USE_FLAX=0
export TRANSFORMERS_NO_TF=1
export TF_CPP_MIN_LOG_LEVEL=3

CONFIG="${1:-configs/experiment.yaml}"

python scripts/train_preference.py --config "${CONFIG}" --method dpo --train_limit 32 --eval_limit 16
python scripts/train_preference.py --config "${CONFIG}" --method simpo --train_limit 32 --eval_limit 16
python scripts/train_preference.py --config "${CONFIG}" --method reward_probe --train_limit 32 --eval_limit 16
python scripts/train_preference.py --config "${CONFIG}" --method rdpo --train_limit 32 --eval_limit 16
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name sft --limit 16
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name dpo --adapter_path outputs/adapters/dpo/final --limit 16
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name simpo --adapter_path outputs/adapters/simpo/final --limit 16
python scripts/evaluate_rewardbench.py --config "${CONFIG}" --model_name rdpo --adapter_path outputs/adapters/rdpo/final --limit 16
python scripts/collect_results.py --config "${CONFIG}"
