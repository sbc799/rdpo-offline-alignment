from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
from datasets import get_dataset_split_names, load_dataset
from tqdm import tqdm

from offline_rl.config import ensure_dir, load_config, method_result_dir
from offline_rl.data import build_prompt_and_full_text, encode_prompt_full
from offline_rl.modeling import load_model_for_scoring, load_tokenizer
from offline_rl.trainer import sequence_logps


def format_duration(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model_name", required=True, help="Result name, e.g. sft, dpo, simpo, rdpo")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def optional_revision(value):
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def load_rewardbench(name: str, split: str):
    try:
        return load_dataset(name, split=split)
    except Exception:
        splits = get_dataset_split_names(name)
        if split in splits:
            raise
        fallback = "filtered" if "filtered" in splits else splits[0]
        return load_dataset(name, split=fallback)


def example_to_pair(example: Mapping[str, Any], tokenizer: Any) -> Tuple[str, str, str]:
    if "chosen" in example and "rejected" in example:
        chosen_prompt, chosen_full = build_prompt_and_full_text(example, tokenizer, "chosen")
        rejected_prompt, rejected_full = build_prompt_and_full_text(example, tokenizer, "rejected")
        return chosen_prompt, chosen_full, rejected_full
    raise KeyError("RewardBench example must contain chosen and rejected fields.")


def pad_rows(rows: List[List[int]], pad_value: int) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    output = torch.full((len(rows), max_len), pad_value, dtype=torch.long)
    for idx, row in enumerate(rows):
        output[idx, : len(row)] = torch.tensor(row, dtype=torch.long)
    return output


def model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def score_full_texts(
    model: Any,
    tokenizer: Any,
    encoded_rows: List[Dict[str, List[int]]],
) -> torch.Tensor:
    device = model_device(model)
    input_ids = pad_rows([row["input_ids"] for row in encoded_rows], tokenizer.pad_token_id).to(device)
    attention_mask = pad_rows([row["attention_mask"] for row in encoded_rows], 0).to(device)
    labels = pad_rows([row["labels"] for row in encoded_rows], -100).to(device)
    _, avg_logps, _ = sequence_logps(model, input_ids, attention_mask, labels)
    return avg_logps.detach().float().cpu()


def batched(iterable: Iterable[Any], batch_size: int) -> Iterable[List[Any]]:
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def main() -> None:
    total_start = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    rb_cfg = cfg["rewardbench"]
    eval_cfg = cfg["rewardbench_eval"]

    model_revision = optional_revision(cfg["model"].get("revision"))
    tokenizer = load_tokenizer(cfg["model"]["name"], model_revision)
    model = load_model_for_scoring(
        model_name=cfg["model"]["name"],
        revision=model_revision,
        adapter_path=args.adapter_path,
        load_in_4bit=bool(cfg["training"]["load_in_4bit"]),
        bf16=bool(cfg["training"]["bf16"]),
    )

    dataset = load_rewardbench(rb_cfg["name"], rb_cfg["split"])
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    result_dir = ensure_dir(method_result_dir(cfg, args.model_name) / "rewardbench")
    rows: List[Dict[str, Any]] = []
    examples = list(dataset)

    for batch in tqdm(list(batched(examples, int(eval_cfg["batch_size"]))), desc="RewardBench"):
        chosen_rows = []
        rejected_rows = []
        metas = []
        for example in batch:
            prompt_text, chosen_full, rejected_full = example_to_pair(example, tokenizer)
            chosen_rows.append(
                encode_prompt_full(
                    tokenizer,
                    prompt_text,
                    chosen_full,
                    max_length=int(eval_cfg["max_length"]),
                    max_prompt_length=int(eval_cfg["max_prompt_length"]),
                )
            )
            rejected_rows.append(
                encode_prompt_full(
                    tokenizer,
                    prompt_text,
                    rejected_full,
                    max_length=int(eval_cfg["max_length"]),
                    max_prompt_length=int(eval_cfg["max_prompt_length"]),
                )
            )
            metas.append(example)

        chosen_scores = score_full_texts(model, tokenizer, chosen_rows)
        rejected_scores = score_full_texts(model, tokenizer, rejected_rows)
        for example, chosen_score, rejected_score in zip(metas, chosen_scores, rejected_scores):
            subset = example.get("subset", example.get("category", "unknown"))
            correct = float(chosen_score > rejected_score)
            rows.append(
                {
                    "subset": subset,
                    "chosen_score": float(chosen_score),
                    "rejected_score": float(rejected_score),
                    "correct": correct,
                }
            )

    by_subset: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        by_subset[str(row["subset"])].append(float(row["correct"]))

    summary = {
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "score_mode": eval_cfg["score_mode"],
        "num_examples": len(rows),
        "overall_accuracy": sum(row["correct"] for row in rows) / max(len(rows), 1),
        "subset_accuracy": {
            subset: sum(values) / max(len(values), 1) for subset, values in sorted(by_subset.items())
        },
    }
    total_elapsed_seconds = time.time() - total_start
    summary["total_elapsed_seconds"] = total_elapsed_seconds
    summary["total_elapsed"] = format_duration(total_elapsed_seconds)

    with open(result_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(result_dir / "examples.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subset", "chosen_score", "rejected_score", "correct"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(f"Total elapsed: {summary['total_elapsed']} ({total_elapsed_seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
