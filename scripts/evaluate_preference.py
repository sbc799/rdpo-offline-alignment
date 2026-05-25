from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
from peft import PeftModel
from transformers import TrainingArguments

from offline_rl.config import ensure_dir, load_config, method_output_dir
from offline_rl.data import PreferenceDataCollator
from offline_rl.modeling import attach_reward_head, load_base_model, load_tokenizer
from offline_rl.trainer import PreferenceTrainer
from scripts.train_preference import (
    build_loss_config,
    build_probe_weighted_dataset,
    load_preference_split,
    method_run_output_dir,
    optional_revision,
    tokenize_dataset,
    tokenize_rdpo_dataset,
)


def format_duration(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--method", choices=["sft", "dpo", "simpo", "rdpo", "reward_probe"], required=True)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--eval_limit", type=int, default=None)
    parser.add_argument("--shuffle_eval", action="store_true")
    parser.add_argument("--subset_seed", type=int, default=None)
    parser.add_argument("--run_suffix", default=None)
    parser.add_argument("--eval_batches", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--output_path", default=None)
    return parser.parse_args()


def default_run_adapter_path(cfg: Dict, method: str, run_suffix: str | None = None) -> Optional[str]:
    if method in {"sft", "reward_probe"}:
        return None
    return str(method_run_output_dir(cfg, method, run_suffix) / "final")


def trainer_method(method: str) -> str:
    if method == "sft":
        return "simpo"
    return method


def load_eval_model(cfg: Dict, method: str, adapter_path: Optional[str]):
    revision = optional_revision(cfg["model"].get("revision"))
    model = load_base_model(
        model_name=cfg["model"]["name"],
        revision=revision,
        load_in_4bit=bool(cfg["training"]["load_in_4bit"]),
        bf16=bool(cfg["training"]["bf16"]),
        gradient_checkpointing=False,
    )

    if method == "reward_probe":
        model = attach_reward_head(model, cfg.get("reward_probe_head"))
        head_path = Path(adapter_path or method_output_dir(cfg, method) / "final") / "reward_head.pt"
        model.reward_head.load_state_dict(torch.load(head_path, map_location="cpu"))
        return model

    if method != "sft":
        if adapter_path is None:
            raise ValueError(f"{method} requires an adapter path.")
        model = PeftModel.from_pretrained(model, adapter_path)
    return model


@torch.no_grad()
def evaluate_preference(trainer: PreferenceTrainer, max_batches: int) -> Dict[str, float]:
    dataloader = trainer.get_eval_dataloader()
    model = trainer.model
    model.eval()
    totals: Dict[str, float] = {}
    count = 0
    for idx, batch in enumerate(dataloader):
        if idx >= max_batches:
            break
        batch = trainer._prepare_inputs(batch)
        loss, metrics = trainer.batch_loss_and_metrics(model, batch)
        metrics["loss"] = loss
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().float().mean().item())
        count += 1
    model.train()
    return {key: value / max(count, 1) for key, value in totals.items()}


def main() -> None:
    total_start = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    method = args.method
    adapter_path = args.adapter_path or default_run_adapter_path(cfg, method, args.run_suffix)

    revision = optional_revision(cfg["model"].get("revision"))
    tokenizer = load_tokenizer(cfg["model"]["name"], revision)
    eval_raw = load_preference_split(cfg["preference_data"], "eval_split", "eval_file")
    if args.eval_limit:
        if args.shuffle_eval:
            eval_raw = eval_raw.shuffle(seed=int(args.subset_seed or cfg["project"]["seed"]))
        eval_raw = eval_raw.select(range(min(args.eval_limit, len(eval_raw))))
    if method == "rdpo":
        eval_raw, _ = build_probe_weighted_dataset(cfg, eval_raw, tokenizer, args.run_suffix)
        eval_dataset = tokenize_rdpo_dataset(eval_raw, tokenizer, cfg["training"])
    else:
        eval_dataset = tokenize_dataset(eval_raw, tokenizer, cfg["training"])

    model = load_eval_model(cfg, method, adapter_path)
    batch_size = int(args.batch_size or cfg["training"]["per_device_eval_batch_size"])
    eval_batches = int(args.eval_batches or cfg["training"]["eval_pref_batches"])

    training_args = TrainingArguments(
        output_dir=str(method_run_output_dir(cfg, method, args.run_suffix) / "preference_eval_tmp"),
        per_device_eval_batch_size=batch_size,
        bf16=bool(cfg["training"]["bf16"]),
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = PreferenceTrainer(
        model=model,
        args=training_args,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=PreferenceDataCollator(pad_token_id=tokenizer.pad_token_id),
        loss_config=build_loss_config(trainer_method(method), cfg),
    )

    metrics = {
        "method": method,
        "adapter_path": adapter_path,
        "eval_limit": args.eval_limit,
        "eval_batches": eval_batches,
        "batch_size": batch_size,
        "eval_preference": evaluate_preference(trainer, max_batches=eval_batches),
        "base_model": cfg["model"]["name"],
        "base_revision": revision,
    }
    total_elapsed_seconds = time.time() - total_start
    metrics["total_elapsed_seconds"] = total_elapsed_seconds
    metrics["total_elapsed"] = format_duration(total_elapsed_seconds)

    output_path = args.output_path
    if output_path is None:
        output_path = str(method_run_output_dir(cfg, method, args.run_suffix) / "preference_eval.json")
    output = Path(output_path)
    ensure_dir(output.parent)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Total elapsed: {metrics['total_elapsed']} ({total_elapsed_seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
