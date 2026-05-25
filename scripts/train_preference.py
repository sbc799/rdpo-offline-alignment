from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import TrainerCallback, TrainingArguments, set_seed

from offline_rl.config import ensure_dir, load_config, method_output_dir
from offline_rl.data import PreferenceDataCollator, tokenize_preference_example
from offline_rl.losses import LossConfig
from offline_rl.modeling import attach_lora, attach_reward_head, load_base_model, load_tokenizer
from offline_rl.trainer import PreferenceTrainer


class JsonMetricsCallback(TrainerCallback):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows = []

    def on_log(self, args, state, control, logs=None, **kwargs):  # type: ignore[no-untyped-def]
        if logs:
            row = {"step": int(state.global_step)}
            row.update({k: float(v) for k, v in logs.items() if isinstance(v, (int, float)) and math.isfinite(v)})
            self.rows.append(row)
            with open(self.path, "w", encoding="utf-8") as handle:
                json.dump(self.rows, handle, indent=2)


def format_duration(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--method", choices=["dpo", "simpo", "rdpo", "reward_probe"], required=True)
    parser.add_argument("--train_limit", type=int, default=None)
    parser.add_argument("--eval_limit", type=int, default=None)
    parser.add_argument("--shuffle_train", action="store_true", help="Shuffle before applying --train_limit.")
    parser.add_argument("--shuffle_eval", action="store_true", help="Shuffle before applying --eval_limit.")
    parser.add_argument("--subset_seed", type=int, default=None)
    parser.add_argument("--run_suffix", default=None)
    return parser.parse_args()


def method_run_output_dir(cfg: Dict[str, Any], method: str, run_suffix: str | None = None) -> Path:
    if run_suffix:
        safe_suffix = str(run_suffix).strip().replace("/", "_").replace("\\", "_")
        return method_output_dir(cfg, f"{method}_{safe_suffix}")
    return method_output_dir(cfg, method)


def build_loss_config(method: str, cfg: Dict[str, Any]) -> LossConfig:
    loss_cfg = cfg["loss"]
    return LossConfig(
        method=method,
        dpo_beta=float(loss_cfg["dpo_beta"]),
        simpo_beta=float(loss_cfg["simpo_beta"]),
        simpo_gamma_beta_ratio=float(loss_cfg["simpo_gamma_beta_ratio"]),
        rdpo_lambda=float(loss_cfg["rdpo_lambda"]),
        rdpo_reward_temperature=float(loss_cfg["rdpo_reward_temperature"]),
        rdpo_policy_temperature=float(loss_cfg["rdpo_policy_temperature"]),
        reward_probe_learning_rate=float(loss_cfg.get("reward_probe_learning_rate", 1e-4)),
    )


def optional_revision(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def tokenize_dataset(dataset, tokenizer, train_cfg):  # type: ignore[no-untyped-def]
    keep_columns = [
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_labels",
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_labels",
    ]

    def convert(example):
        return tokenize_preference_example(
            example,
            tokenizer=tokenizer,
            max_length=int(train_cfg["max_length"]),
            max_prompt_length=int(train_cfg["max_prompt_length"]),
        )

    tokenized = dataset.map(convert, remove_columns=dataset.column_names, desc="Tokenizing preferences")
    return tokenized.select_columns(keep_columns)


def tokenize_rdpo_dataset(dataset, tokenizer, train_cfg):  # type: ignore[no-untyped-def]
    keep_columns = [
        "chosen_input_ids",
        "chosen_attention_mask",
        "chosen_labels",
        "rejected_input_ids",
        "rejected_attention_mask",
        "rejected_labels",
        "score_gap",
    ]

    def convert(example):
        return tokenize_preference_example(
            example,
            tokenizer=tokenizer,
            max_length=int(train_cfg["max_length"]),
            max_prompt_length=int(train_cfg["max_prompt_length"]),
        )

    tokenized = dataset.map(convert, remove_columns=dataset.column_names, desc="Tokenizing RDPO preferences")
    return tokenized.select_columns(keep_columns)


def load_preference_split(pref_cfg: Dict[str, Any], split_key: str, file_key: str):
    split = pref_cfg[split_key]
    revision = optional_revision(pref_cfg.get("revision"))
    try:
        return load_dataset(pref_cfg["name"], split=split, revision=revision)
    except Exception:
        return load_dataset(
            pref_cfg["name"],
            data_files={split: pref_cfg[file_key]},
            split=split,
            revision=revision,
        )


def build_probe_weighted_dataset(
    cfg: Dict[str, Any],
    raw_dataset,
    tokenizer,
    run_suffix: str | None = None,
) -> Tuple[Any, Dict[str, float]]:  # type: ignore[no-untyped-def]
    """Score preference pairs with the frozen reward probe and attach `score_gap` for RDPO."""

    probe_dir = method_run_output_dir(cfg, "reward_probe", run_suffix) / "final"
    if not (probe_dir / "reward_head.pt").exists() and run_suffix:
        probe_dir = method_output_dir(cfg, "reward_probe") / "final"
    head_path = probe_dir / "reward_head.pt"
    if not head_path.exists():
        raise FileNotFoundError(f"Missing reward probe at {head_path}. Train it first with --method reward_probe.")

    cache_payload = {
        "model_name": str(cfg["model"]["name"]),
        "model_revision": str(optional_revision(cfg["model"].get("revision"))),
        "dataset_fingerprint": str(getattr(raw_dataset, "_fingerprint", "")),
        "num_examples": len(raw_dataset),
        "max_length": int(cfg["training"]["max_length"]),
        "max_prompt_length": int(cfg["training"]["max_prompt_length"]),
        "reward_head_config": cfg.get("reward_probe_head", {"type": "linear"}),
        "reward_head_mtime_ns": head_path.stat().st_mtime_ns,
        "reward_head_size": head_path.stat().st_size,
    }
    cache_key = hashlib.sha256(json.dumps(cache_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    cache_dir = ensure_dir(Path(cfg["paths"]["output_dir"]) / "probe_cache")
    cache_path = cache_dir / f"{cache_key}.pt"

    margins = None
    cache_hit = False
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        cached_margins = cached.get("margins") if isinstance(cached, dict) else None
        cached_payload = cached.get("payload") if isinstance(cached, dict) else None
        if cached_payload == cache_payload and isinstance(cached_margins, list) and len(cached_margins) == len(raw_dataset):
            margins = [float(value) for value in cached_margins]
            cache_hit = True

    if margins is None:
        print(f"Scoring {len(raw_dataset)} pairs with reward probe...", flush=True)
        tokenized = tokenize_dataset(raw_dataset, tokenizer, cfg["training"])
        model = load_base_model(
            model_name=cfg["model"]["name"],
            revision=optional_revision(cfg["model"].get("revision")),
            load_in_4bit=bool(cfg["training"]["load_in_4bit"]),
            bf16=bool(cfg["training"]["bf16"]),
            gradient_checkpointing=False,
        )
        model = attach_reward_head(model, cfg.get("reward_probe_head"))
        model.reward_head.load_state_dict(torch.load(head_path, map_location="cpu"))

        args = TrainingArguments(
            output_dir=str(method_run_output_dir(cfg, "reward_probe", run_suffix) / "probe_label_tmp"),
            per_device_eval_batch_size=int(cfg["training"]["per_device_eval_batch_size"]),
            bf16=bool(cfg["training"]["bf16"]),
            remove_unused_columns=False,
            report_to="none",
        )
        trainer = PreferenceTrainer(
            model=model,
            args=args,
            eval_dataset=tokenized,
            tokenizer=tokenizer,
            data_collator=PreferenceDataCollator(pad_token_id=tokenizer.pad_token_id),
            loss_config=build_loss_config("reward_probe", cfg),
        )

        margins = []
        model.eval()
        dataloader = trainer.get_eval_dataloader()
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Reward probe labeling", total=len(dataloader)):
                batch = trainer._prepare_inputs(batch)
                _, _, reward_chosen, reward_rejected = trainer._concatenated_forward_with_reward_head(model, batch)
                margins.extend((reward_chosen - reward_rejected).detach().float().cpu().tolist())

        torch.save({"payload": cache_payload, "margins": margins}, cache_path)
        del trainer
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    else:
        print(f"Using cached reward probe labels from {cache_path}", flush=True)

    scored = raw_dataset.add_column("score_gap", margins)
    negative_count = sum(1 for margin in margins if margin < 0)
    stats = {
        "num_examples": float(len(margins)),
        "probe_margin_mean": float(sum(margins) / max(len(margins), 1)),
        "probe_margin_min": float(min(margins, default=0.0)),
        "probe_margin_max": float(max(margins, default=0.0)),
        "probe_negative_ratio": negative_count / max(len(margins), 1),
        "probe_cache_path": str(cache_path),
        "probe_cache_hit": float(cache_hit),
    }
    return scored, stats


@torch.no_grad()
def evaluate_preference_batches(trainer: PreferenceTrainer, max_batches: int) -> Dict[str, float]:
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
    if count == 0:
        return {}
    return {key: value / count for key, value in totals.items()}


def main() -> None:
    total_start = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    method = args.method
    set_seed(int(cfg["project"]["seed"]))

    output_dir = method_run_output_dir(cfg, method, args.run_suffix)
    final_dir = output_dir / "final"
    ensure_dir(output_dir)

    model_revision = optional_revision(cfg["model"].get("revision"))
    tokenizer = load_tokenizer(cfg["model"]["name"], model_revision)
    pref_cfg = cfg["preference_data"]
    train_raw = load_preference_split(pref_cfg, "train_split", "train_file")
    eval_raw = load_preference_split(pref_cfg, "eval_split", "eval_file")

    if args.train_limit:
        if args.shuffle_train:
            train_raw = train_raw.shuffle(seed=int(args.subset_seed or cfg["project"]["seed"]))
        train_raw = train_raw.select(range(min(args.train_limit, len(train_raw))))
    if args.eval_limit:
        if args.shuffle_eval:
            eval_raw = eval_raw.shuffle(seed=int(args.subset_seed or cfg["project"]["seed"]))
        eval_raw = eval_raw.select(range(min(args.eval_limit, len(eval_raw))))

    probe_stats = None
    rdpo_eval_probe_stats = None
    if method == "rdpo":
        train_raw, probe_stats = build_probe_weighted_dataset(cfg, train_raw, tokenizer, args.run_suffix)
        eval_raw, rdpo_eval_probe_stats = build_probe_weighted_dataset(cfg, eval_raw, tokenizer, args.run_suffix)

    if method == "rdpo":
        train_dataset = tokenize_rdpo_dataset(train_raw, tokenizer, cfg["training"])
        eval_dataset = tokenize_rdpo_dataset(eval_raw, tokenizer, cfg["training"])
    else:
        train_dataset = tokenize_dataset(train_raw, tokenizer, cfg["training"])
        eval_dataset = tokenize_dataset(eval_raw, tokenizer, cfg["training"])

    model = load_base_model(
        model_name=cfg["model"]["name"],
        revision=model_revision,
        load_in_4bit=bool(cfg["training"]["load_in_4bit"]),
        bf16=bool(cfg["training"]["bf16"]),
        gradient_checkpointing=bool(cfg["training"]["gradient_checkpointing"]),
    )
    if method == "reward_probe":
        for param in model.parameters():
            param.requires_grad_(False)
        model = attach_reward_head(model, cfg.get("reward_probe_head"))
    else:
        model = attach_lora(
            model,
            cfg["lora"],
            is_quantized=bool(cfg["training"]["load_in_4bit"]),
        )

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=float(cfg["training"]["num_train_epochs"]),
        per_device_train_batch_size=int(cfg["training"]["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(cfg["training"]["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(cfg["training"]["gradient_accumulation_steps"]),
        learning_rate=float(cfg["training"]["learning_rate"]),
        lr_scheduler_type=str(cfg["training"]["lr_scheduler_type"]),
        warmup_ratio=float(cfg["training"]["warmup_ratio"]),
        optim=str(cfg["training"]["optim"]),
        bf16=bool(cfg["training"]["bf16"]),
        logging_steps=int(cfg["training"]["logging_steps"]),
        save_steps=int(cfg["training"]["save_steps"]),
        save_strategy="steps",
        save_total_limit=int(cfg["training"]["save_total_limit"]),
        remove_unused_columns=False,
        report_to="none",
        gradient_checkpointing=bool(cfg["training"]["gradient_checkpointing"]),
    )

    trainer = PreferenceTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=PreferenceDataCollator(pad_token_id=tokenizer.pad_token_id),
        loss_config=build_loss_config(method, cfg),
        callbacks=[JsonMetricsCallback(output_dir / "training_log.json")],
    )

    train_result = trainer.train()
    ensure_dir(final_dir)
    if method == "reward_probe":
        torch.save(trainer.model.reward_head.state_dict(), final_dir / "reward_head.pt")
        with open(final_dir / "reward_head_config.json", "w", encoding="utf-8") as handle:
            json.dump(cfg.get("reward_probe_head", {"type": "linear"}), handle, indent=2)
    else:
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

    pref_metrics = evaluate_preference_batches(
        trainer,
        max_batches=int(cfg["training"]["eval_pref_batches"]),
    )
    metrics = {
        "method": method,
        "train_result": train_result.metrics,
        "eval_preference": pref_metrics,
        "final_adapter": str(final_dir),
        "base_model": cfg["model"]["name"],
        "base_revision": model_revision,
    }
    if probe_stats is not None:
        metrics["probe_routing"] = probe_stats
    if rdpo_eval_probe_stats is not None:
        metrics["rdpo_eval_probe"] = rdpo_eval_probe_stats
    total_elapsed_seconds = time.time() - total_start
    metrics["total_elapsed_seconds"] = total_elapsed_seconds
    metrics["total_elapsed"] = format_duration(total_elapsed_seconds)
    with open(output_dir / "train_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Total elapsed: {metrics['total_elapsed']} ({total_elapsed_seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
