from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from offline_rl.config import ensure_dir, load_config


METRIC_KEYS = {
    "ifeval": {
        "ifeval_prompt_strict": ["prompt_level_strict_acc", "prompt_level_strict_acc,none"],
        "ifeval_inst_strict": ["inst_level_strict_acc", "inst_level_strict_acc,none"],
    },
    "mmlu": {"mmlu": ["acc,none", "acc"]},
    "gsm8k": {
        "gsm8k": [
            "exact_match,flexible-extract",
            "exact_match,strict-match",
            "exact_match",
            "acc,none",
        ]
    },
    "arc_challenge": {"arc_challenge": ["acc_norm,none", "acc_norm", "acc,none", "acc"]},
    "hellaswag": {"hellaswag": ["acc_norm,none", "acc_norm", "acc,none", "acc"]},
    "truthfulqa_mc2": {"truthfulqa_mc2": ["mc2,none", "mc2"]},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--models", default="sft,dpo,simpo,rdpo")
    return parser.parse_args()


def iter_json_files(path: Path) -> Iterable[Path]:
    if not path.exists():
        return []
    return sorted(path.rglob("*.json"))


def load_lm_eval_task(result_root: Path, task: str) -> Dict[str, Any]:
    task_dir = result_root / task
    for path in iter_json_files(task_dir):
        if path.name == "commands.json" or "samples" in path.name:
            continue
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if "results" in data:
            return data["results"]
    return {}


def pick_metric(task_results: Dict[str, Any], task: str, candidates: Iterable[str]) -> Optional[float]:
    task_payload = task_results.get(task)
    if task_payload is None and len(task_results) == 1:
        task_payload = next(iter(task_results.values()))
    if not isinstance(task_payload, dict):
        return None
    for key in candidates:
        if key in task_payload:
            return float(task_payload[key])
    return None


def load_rewardbench(path: Path) -> Optional[float]:
    summary = path / "rewardbench" / "summary.json"
    if not summary.exists():
        return None
    with open(summary, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return float(data["overall_accuracy"])


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    result_dir = Path(cfg["paths"]["result_dir"])
    out_dir = ensure_dir(result_dir)
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    rows = []

    for model in models:
        model_root = result_dir / model
        row: Dict[str, Any] = {"model": model}
        rb_acc = load_rewardbench(model_root)
        row["rewardbench_acc"] = rb_acc
        lm_root = model_root / "lm_eval"
        for task, output_map in METRIC_KEYS.items():
            task_results = load_lm_eval_task(lm_root, task)
            for out_name, candidates in output_map.items():
                row[out_name] = pick_metric(task_results, task, candidates)
        rows.append(row)

    columns = [
        "model",
        "rewardbench_acc",
        "ifeval_prompt_strict",
        "ifeval_inst_strict",
        "mmlu",
        "gsm8k",
        "arc_challenge",
        "hellaswag",
        "truthfulqa_mc2",
    ]
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    with open(out_dir / "summary.md", "w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for row in rows:
            values = []
            for column in columns:
                value = row.get(column)
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                elif value is None:
                    values.append("")
                else:
                    values.append(str(value))
            handle.write("| " + " | ".join(values) + " |\n")

    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
