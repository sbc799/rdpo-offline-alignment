#!/usr/bin/env bash
set -euo pipefail

export USE_TF=0
export USE_FLAX=0
export TRANSFORMERS_NO_TF=1
export TF_CPP_MIN_LOG_LEVEL=3

CONFIG="${1:-configs/experiment.yaml}"

python scripts/train_preference.py --config "${CONFIG}" --method reward_probe
python scripts/train_preference.py --config "${CONFIG}" --method dpo
python scripts/train_preference.py --config "${CONFIG}" --method simpo
python scripts/train_preference.py --config "${CONFIG}" --method rdpo
