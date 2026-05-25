from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from offline_rl.config import ensure_dir, load_config, method_result_dir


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
    parser.add_argument("--tasks", default=None, help="Optional comma-separated task subset.")
    parser.add_argument("--batch_size", default=None, help="Override lm-eval batch size, e.g. 8, 16, 32, or auto.")
    return parser.parse_args()


def optional_revision(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def build_model_args(cfg: Dict[str, Any], adapter_path: str | None) -> str:
    revision = optional_revision(cfg["model"].get("revision"))
    parts = [
        f"pretrained={cfg['model']['name']}",
        "dtype=bfloat16",
        "trust_remote_code=False",
    ]
    if revision:
        parts.append(f"revision={revision}")
    if adapter_path:
        parts.append(f"peft={adapter_path}")
    return ",".join(parts)


def run_with_progress(command: List[str], env: Dict[str, str], task_name: str, interval_seconds: int = 30) -> None:
    start = time.time()
    process = subprocess.Popen(command, env=env)
    spinner = ["|", "/", "-", "\\"]
    tick = 0
    while process.poll() is None:
        elapsed = int(time.time() - start)
        print(
            f"[{task_name}] {spinner[tick % len(spinner)]} still running, elapsed {elapsed // 60:02d}:{elapsed % 60:02d}",
            flush=True,
        )
        tick += 1
        time.sleep(interval_seconds)

    elapsed = int(time.time() - start)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    print(f"[{task_name}] done in {elapsed // 60:02d}:{elapsed % 60:02d}", flush=True)


def main() -> None:
    total_start = time.time()
    args = parse_args()
    cfg = load_config(args.config)
    eval_cfg = cfg["lm_eval"]
    batch_size = str(args.batch_size or eval_cfg["batch_size"])
    allowed_tasks = None
    if args.tasks:
        allowed_tasks = {task.strip() for task in args.tasks.split(",") if task.strip()}

    result_root = ensure_dir(method_result_dir(cfg, args.model_name) / "lm_eval")
    model_args = build_model_args(cfg, args.adapter_path)
    commands: List[Dict[str, Any]] = []

    for task in eval_cfg["tasks"]:
        task_name = task["name"]
        if allowed_tasks and task_name not in allowed_tasks:
            continue
        out_dir = ensure_dir(result_root / task_name)
        command = [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            model_args,
            "--tasks",
            task_name,
            "--num_fewshot",
            str(int(task["fewshot"])),
            "--batch_size",
            batch_size,
            "--output_path",
            str(out_dir),
        ]
        if bool(eval_cfg.get("apply_chat_template", True)):
            command.append("--apply_chat_template")
        if args.limit:
            command.extend(["--limit", str(args.limit)])
        commands.append({"task": task_name, "command": command})

    manifest = result_root / "commands.json"
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump(commands, handle, indent=2)

    env = os.environ.copy()
    env["USE_TF"] = "0"
    env["USE_FLAX"] = "0"
    env["TRANSFORMERS_NO_TF"] = "1"
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"

    for item in commands:
        print(f"Running lm-eval task: {item['task']}")
        run_with_progress(item["command"], env=env, task_name=item["task"])

    total_elapsed_seconds = time.time() - total_start
    total_elapsed = format_duration(total_elapsed_seconds)
    summary = {
        "model_name": args.model_name,
        "tasks": [item["task"] for item in commands],
        "total_elapsed_seconds": total_elapsed_seconds,
        "total_elapsed": total_elapsed,
    }
    with open(result_root / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Total elapsed: {total_elapsed} ({total_elapsed_seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
