# Reward-Distilled Preference Optimization

This repository contains a clean implementation of three offline preference
optimization baselines for small language models:

- **DPO**: reference-based Direct Preference Optimization.
- **SimPO**: reference-free preference optimization with average-logprob margins.
- **RDPO**: Reward-Distilled Preference Optimization, which trains a frozen
  reward probe and distills its pairwise margin into the policy likelihood
  margin.

The main experiments use Qwen2.5-1.5B-Instruct with LoRA adapters on
UltraFeedback Binarized. RewardBench and IFEval scripts are included for
out-of-domain pairwise scoring and instruction-following evaluation.

## Repository layout

```text
configs/                 Experiment configuration
src/offline_rl/          Dataset, model, loss, and trainer code
scripts/train_preference.py
scripts/evaluate_preference.py
scripts/evaluate_rewardbench.py
scripts/evaluate_lm_eval.py
scripts/collect_results.py
report/                  Paper-style report source and generated figures/tables
URPS_poster/             Poster source
```

Large artifacts such as base model weights, LoRA adapters, checkpoints, probe
caches, and evaluation outputs are intentionally ignored by git. Upload final
adapters and reward-probe weights to Hugging Face rather than committing them to
GitHub.

## Model Weights

Trained LoRA adapters and the RDPO reward-probe head are hosted on Hugging Face:

[Hugging Face model repository](https://huggingface.co/sbc799/qwen2.5-1.5b-ultrafeedback-rdpo-adapters)

The Hugging Face repository contains:

- `dpo/final`: DPO LoRA adapter
- `simpo/final`: SimPO LoRA adapter
- `rdpo/final`: RDPO LoRA adapter
- `reward_probe/final`: reward-probe head used by RDPO
- `experiment.yaml`: training configuration

## Setup

```bash
pip install -e .
pip install -r requirements-colab.txt
```

The code disables TensorFlow and Flax imports by default to reduce unnecessary
startup overhead in Colab/AutoDL environments.

## Configuration

The main configuration is `configs/experiment.yaml`. The final experimental
setting used:

- Base model: `/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct`
- Dataset: `HuggingFaceH4/ultrafeedback_binarized`
- LoRA: rank 8, alpha 16, dropout 0.05
- Max length / prompt length: 1024 / 256
- Policy learning rate: `1.0e-5`
- Reward-probe learning rate: `1.0e-4`
- DPO beta: `0.01`
- SimPO beta: `2.5`, logit offset: `0.1`
- RDPO lambda: `3.0`
- RDPO reward temperature: `0.2`
- RDPO policy temperature: `0.3`

## Train

Train all methods in the intended order:

```bash
bash scripts/run_train_all.sh configs/experiment.yaml
```

Or run methods individually:

```bash
python scripts/train_preference.py --config configs/experiment.yaml --method dpo
python scripts/train_preference.py --config configs/experiment.yaml --method simpo

# RDPO requires a trained reward probe first.
python scripts/train_preference.py --config configs/experiment.yaml --method reward_probe
python scripts/train_preference.py --config configs/experiment.yaml --method rdpo
```

For quick checks:

```bash
bash scripts/run_smoke_test.sh configs/experiment.yaml
```

## Evaluate UltraFeedback preference accuracy

```bash
python scripts/evaluate_preference.py \
  --config configs/experiment.yaml \
  --method simpo \
  --adapter_path outputs/adapters/simpo/final \
  --eval_limit 2000 \
  --batch_size 8 \
  --eval_batches 250
```

For the base model:

```bash
python scripts/evaluate_preference.py \
  --config configs/experiment.yaml \
  --method sft \
  --eval_limit 2000 \
  --batch_size 8 \
  --eval_batches 250
```

For RDPO, `evaluate_preference.py` will load the reward probe and attach the
probe margin to the evaluation pairs before computing the RDPO diagnostics.

## RewardBench

```bash
python scripts/evaluate_rewardbench.py \
  --config configs/experiment.yaml \
  --model_name rdpo \
  --adapter_path outputs/adapters/rdpo/final
```

Run the bundled script for SFT, DPO, SimPO, and RDPO:

```bash
bash scripts/run_eval_rewardbench_all.sh configs/experiment.yaml
```

## IFEval and lm-eval

```bash
python scripts/evaluate_lm_eval.py \
  --config configs/experiment.yaml \
  --model_name rdpo \
  --adapter_path outputs/adapters/rdpo/final \
  --tasks ifeval
```

## Collect summaries

```bash
python scripts/collect_results.py --config configs/experiment.yaml
```

This writes `results/summary.csv` and `results/summary.md`.

## Uploading trained adapters

Do not commit `outputs/` to GitHub. Upload final artifacts to Hugging Face
instead. The important directories are:

```text
outputs/adapters/dpo/final
outputs/adapters/simpo/final
outputs/adapters/rdpo/final
outputs/adapters/reward_probe/final
```

The base model should be referenced by name or local path and should not be
included in this repository.
