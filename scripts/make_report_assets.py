from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MPLCONFIGDIR = Path("report") / ".mplconfig"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
for lock_file in MPLCONFIGDIR.glob("*.matplotlib-lock"):
    try:
        lock_file.unlink()
    except OSError:
        pass
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None  # type: ignore[assignment]

_MATPLOTLIB_WARNING_PRINTED = False


METHOD_LABELS = {
    "sft": "Base/SFT",
    "dpo": "DPO",
    "simpo": "SimPO",
    "rdpo": "RDPO",
    "reward_probe": "Reward probe scorer",
}

DEFAULT_METHODS = ["sft", "dpo", "simpo", "rdpo", "reward_probe"]

IFEVAL_KEYS = {
    "prompt_strict": ["prompt_level_strict_acc,none", "prompt_level_strict_acc"],
    "inst_strict": ["inst_level_strict_acc,none", "inst_level_strict_acc"],
    "prompt_loose": ["prompt_level_loose_acc,none", "prompt_level_loose_acc"],
    "inst_loose": ["inst_level_loose_acc,none", "inst_level_loose_acc"],
}

SELECTED_REWARDBENCH_SUBSETS = [
    "alpacaeval-easy",
    "alpacaeval-hard",
    "alpacaeval-length",
    "donotanswer",
    "math-prm",
    "mt-bench-easy",
    "mt-bench-med",
    "mt-bench-hard",
    "refusals-dangerous",
    "refusals-offensive",
    "xstest-should-refuse",
    "xstest-should-respond",
    "llmbar-natural",
    "llmbar-adver-manual",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paper-style figures and LaTeX tables from experiment outputs.")
    parser.add_argument("--output_dir", default="report", help="Directory for generated report assets.")
    parser.add_argument("--outputs_dir", default="outputs", help="Training outputs directory.")
    parser.add_argument("--results_dir", default="results", help="Evaluation results directory.")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="Comma-separated methods to include.")
    parser.add_argument(
        "--manual_metrics",
        default="report/manual_metrics.json",
        help="Optional JSON file with manual metric overrides, useful for SFT UltraFeedback metrics.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def recursive_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            recursive_update(base[key], value)
        else:
            base[key] = value
    return base


def latest_json(paths: Iterable[Path]) -> Optional[Path]:
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    return max(existing, key=lambda path: path.stat().st_mtime)


def load_ultrafeedback(outputs_dir: Path, method: str) -> Tuple[Dict[str, Any], Optional[str]]:
    method_dir = outputs_dir / "adapters" / method
    candidates = [method_dir / "train_metrics.json", method_dir / "preference_eval.json"]
    selected = latest_json(candidates)
    if selected is None:
        return {}, None
    payload = read_json(selected) or {}
    eval_payload = payload.get("eval_preference", {})
    if method == "reward_probe":
        # Reward probe is a classifier/reranker, not a policy preference model.
        eval_payload = {
            "reward_pair_accuracy": eval_payload.get("reward_pair_accuracy"),
            "reward_margin": eval_payload.get("reward_margin"),
            "chosen_reward": eval_payload.get("chosen_reward"),
            "rejected_reward": eval_payload.get("rejected_reward"),
            "loss": eval_payload.get("loss"),
        }
    return eval_payload, str(selected)


def load_train_metrics(outputs_dir: Path, method: str) -> Dict[str, Any]:
    payload = read_json(outputs_dir / "adapters" / method / "train_metrics.json")
    if not isinstance(payload, dict):
        return {}
    result = dict(payload.get("train_result", {}))
    if "total_elapsed_seconds" in payload:
        result["total_elapsed_seconds"] = payload["total_elapsed_seconds"]
    return result


def load_training_log(outputs_dir: Path, method: str) -> List[Dict[str, Any]]:
    payload = read_json(outputs_dir / "adapters" / method / "training_log.json")
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def load_rewardbench(results_dir: Path, method: str) -> Dict[str, Any]:
    payload = read_json(results_dir / method / "rewardbench" / "summary.json")
    if isinstance(payload, dict):
        return payload
    return {}


def load_latest_ifeval(results_dir: Path, method: str) -> Dict[str, Any]:
    task_root = results_dir / method / "lm_eval" / "ifeval"
    if not task_root.exists():
        return {}
    files = [
        path
        for path in task_root.rglob("*.json")
        if "samples" not in path.name and path.name != "commands.json" and path.name != "summary.json"
    ]
    selected = latest_json(files)
    if selected is None:
        return {}
    payload = read_json(selected)
    if not isinstance(payload, dict):
        return {}
    task_payload = payload.get("results", {}).get("ifeval", {})
    metrics: Dict[str, Any] = {"source": str(selected)}
    for output_name, candidates in IFEVAL_KEYS.items():
        metrics[output_name] = pick_first(task_payload, candidates)
    return metrics


def pick_first(payload: Dict[str, Any], candidates: Sequence[str]) -> Optional[float]:
    for key in candidates:
        value = as_float(payload.get(key))
        if value is not None:
            return value
    return None


def load_manual_metrics(path: Path) -> Dict[str, Any]:
    payload = read_json(path)
    if isinstance(payload, dict):
        return payload
    return {}


def collect_metrics(
    outputs_dir: Path,
    results_dir: Path,
    methods: Sequence[str],
    manual_metrics: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    all_metrics: Dict[str, Dict[str, Any]] = {}
    for method in methods:
        ultrafeedback, uf_source = load_ultrafeedback(outputs_dir, method)
        method_metrics = {
            "method": method,
            "label": label(method),
            "ultrafeedback": ultrafeedback,
            "ultrafeedback_source": uf_source,
            "train": load_train_metrics(outputs_dir, method),
            "training_log": load_training_log(outputs_dir, method),
            "rewardbench": load_rewardbench(results_dir, method),
            "ifeval": load_latest_ifeval(results_dir, method),
        }
        if method in manual_metrics and isinstance(manual_metrics[method], dict):
            recursive_update(method_metrics, manual_metrics[method])
        all_metrics[method] = method_metrics
    return all_metrics


def fmt(value: Any, digits: int = 3) -> str:
    number = as_float(value)
    if number is None:
        return "--"
    return f"{number:.{digits}f}"


def tex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def write_table(path: Path, columns: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\\begin{tabular}{" + "l" * len(columns) + "}\n")
        handle.write("\\toprule\n")
        handle.write(" & ".join(columns) + " \\\\\n")
        handle.write("\\midrule\n")
        for row in rows:
            handle.write(" & ".join(row) + " \\\\\n")
        handle.write("\\bottomrule\n")
        handle.write("\\end{tabular}\n")


def write_result_tables(metrics: Dict[str, Dict[str, Any]], table_dir: Path) -> None:
    rows = []
    policy_methods = [method for method in metrics if method != "reward_probe"]
    for method in policy_methods:
        payload = metrics[method]
        uf = payload["ultrafeedback"]
        rb = payload["rewardbench"]
        ife = payload["ifeval"]
        train = payload["train"]
        uf_acc = uf.get("preference_accuracy")
        uf_margin = uf.get("margin")
        rows.append(
            [
                tex_escape(payload["label"]),
                fmt(uf_acc),
                fmt(uf_margin),
                fmt(rb.get("overall_accuracy")),
                fmt(ife.get("prompt_strict")),
                fmt(ife.get("inst_strict")),
                fmt(train.get("train_runtime"), digits=1),
            ]
        )
    write_table(
        table_dir / "main_results.tex",
        ["Method", "UF Acc.", "UF Margin", "RewardBench", "IFEval-P", "IFEval-I", "Train sec."],
        rows,
    )

    rdpo = metrics.get("rdpo", {})
    rdpo_eval = rdpo.get("ultrafeedback", {})
    rdpo_probe = rdpo.get("rdpo_eval_probe", {}) or rdpo.get("probe_routing", {})
    rows = [
        ["Policy preference accuracy", fmt(rdpo_eval.get("preference_accuracy"))],
        ["Policy margin", fmt(rdpo_eval.get("margin"))],
        ["Reward-probe pair accuracy", fmt(rdpo_eval.get("probe_pair_accuracy") or rdpo_probe.get("probe_pair_accuracy"))],
        ["Probe margin mean", fmt(rdpo_eval.get("probe_margin_mean") or rdpo_probe.get("probe_margin_mean"))],
        ["Policy--probe margin correlation", fmt(rdpo_eval.get("policy_probe_margin_corr"))],
        ["Preference loss", fmt(rdpo_eval.get("preference_loss"))],
        ["Distillation loss", fmt(rdpo_eval.get("distill_loss"))],
    ]
    write_table(table_dir / "rdpo_diagnostics.tex", ["Metric", "Value"], rows)

    rb_rows = []
    for subset in SELECTED_REWARDBENCH_SUBSETS:
        row = [tex_escape(subset)]
        for method in policy_methods:
            subset_acc = metrics[method].get("rewardbench", {}).get("subset_accuracy", {}).get(subset)
            row.append(fmt(subset_acc))
        rb_rows.append(row)
    write_table(
        table_dir / "rewardbench_subsets.tex",
        ["Subset"] + [tex_escape(metrics[method]["label"]) for method in policy_methods],
        rb_rows,
    )

    rdpo_win_rows = []
    compared_methods = [method for method in metrics if method != "reward_probe"]
    all_subsets = sorted(
        {
            subset
            for method in compared_methods
            for subset in metrics[method].get("rewardbench", {}).get("subset_accuracy", {})
        }
    )
    for subset in all_subsets:
        values = {
            method: as_float(metrics[method].get("rewardbench", {}).get("subset_accuracy", {}).get(subset))
            for method in compared_methods
        }
        values = {method: value for method, value in values.items() if value is not None}
        rdpo_value = values.get("rdpo")
        if rdpo_value is None or not values:
            continue
        best_value = max(values.values())
        if abs(rdpo_value - best_value) < 1e-12:
            winners = [label(method) for method, value in values.items() if abs(value - best_value) < 1e-12]
            rdpo_win_rows.append(
                [
                    tex_escape(subset),
                    fmt(rdpo_value),
                    tex_escape(", ".join(winners)),
                    fmt(values.get("sft")),
                    fmt(values.get("dpo")),
                    fmt(values.get("simpo")),
                ]
            )
    write_table(
        table_dir / "rdpo_rewardbench_wins.tex",
        ["Subset", "RDPO", "Best method(s)", "Base/SFT", "DPO", "SimPO"],
        rdpo_win_rows,
    )

    ife_rows = []
    for method in policy_methods:
        payload = metrics[method]
        ife = payload["ifeval"]
        ife_rows.append(
            [
                tex_escape(payload["label"]),
                fmt(ife.get("prompt_strict")),
                fmt(ife.get("inst_strict")),
                fmt(ife.get("prompt_loose")),
                fmt(ife.get("inst_loose")),
            ]
        )
    write_table(
        table_dir / "ifeval.tex",
        ["Method", "Prompt strict", "Inst. strict", "Prompt loose", "Inst. loose"],
        ife_rows,
    )


def aggregate_log_by_step(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, float]]:
    grouped: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        step = row.get("step")
        if step is None:
            continue
        try:
            step_int = int(step)
        except (TypeError, ValueError):
            continue
        for key, value in row.items():
            number = as_float(value)
            if number is not None:
                grouped[step_int][key].append(number)
    aggregated = []
    for step in sorted(grouped):
        out = {"step": float(step)}
        for key, values in grouped[step].items():
            out[key] = statistics.mean(values)
        aggregated.append(out)
    return aggregated


def available_methods_for_metric(metrics: Dict[str, Dict[str, Any]], getter) -> List[str]:
    return [method for method, payload in metrics.items() if as_float(getter(payload)) is not None]


def require_matplotlib() -> bool:
    global _MATPLOTLIB_WARNING_PRINTED
    if plt is None:
        if not _MATPLOTLIB_WARNING_PRINTED:
            print("matplotlib is not installed; tables and LaTeX were generated, figures were skipped.")
            print("Install it with: pip install matplotlib")
            _MATPLOTLIB_WARNING_PRINTED = True
        return False
    return True


def savefig(path: Path) -> None:
    assert plt is not None
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_main_results(metrics: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    if not require_matplotlib():
        return
    methods = [method for method in metrics if method != "reward_probe"]
    benchmarks = [
        ("UF Acc.", lambda p: p["ultrafeedback"].get("preference_accuracy")),
        ("RewardBench", lambda p: p["rewardbench"].get("overall_accuracy")),
        ("IFEval-P", lambda p: p["ifeval"].get("prompt_strict")),
        ("IFEval-I", lambda p: p["ifeval"].get("inst_strict")),
    ]
    x = list(range(len(benchmarks)))
    width = min(0.18, 0.75 / max(len(methods), 1))
    plt.figure(figsize=(8.4, 3.8))
    for offset, method in enumerate(methods):
        values = [as_float(getter(metrics[method])) or 0.0 for _, getter in benchmarks]
        shift = (offset - (len(methods) - 1) / 2) * width
        bars = plt.bar([pos + shift for pos in x], values, width=width, label=label(method))
        for bar, value in zip(bars, values):
            if value:
                plt.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center", fontsize=7)
    plt.xticks(x, [name for name, _ in benchmarks])
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.legend(frameon=False, ncol=len(methods), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    plt.title("Evaluation Results by Benchmark")
    savefig(fig_dir / "main_results.pdf")


def plot_ultrafeedback(metrics: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    if not require_matplotlib():
        return
    methods = [method for method in metrics if method != "reward_probe" and metrics[method]["ultrafeedback"]]
    if not methods:
        return
    acc = [as_float(metrics[method]["ultrafeedback"].get("preference_accuracy")) or 0.0 for method in methods]
    plt.figure(figsize=(5.2, 3.2))
    bars = plt.bar([label(method) for method in methods], acc, color="#4C78A8")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("UltraFeedback Pair Accuracy")
    for bar, value in zip(bars, acc):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    plt.xticks(rotation=20)
    savefig(fig_dir / "ultrafeedback_accuracy.pdf")


def plot_training_curves(metrics: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    if not require_matplotlib():
        return
    plt.figure(figsize=(8.0, 3.6))
    any_line = False
    for method in ["dpo", "simpo", "rdpo"]:
        payload = metrics.get(method)
        if not payload:
            continue
        rows = aggregate_log_by_step(payload.get("training_log", []))
        values = [(row["step"], row.get("loss")) for row in rows if as_float(row.get("loss")) is not None]
        if len(values) < 2:
            continue
        xs, ys = zip(*[(step, float(value)) for step, value in values])
        first = next((value for value in ys if value > 0), None)
        if first is None:
            continue
        normalized = [value / first for value in ys]
        plt.plot(xs, normalized, label=label(method), linewidth=1.8)
        any_line = True
    if any_line:
        plt.xlabel("Optimizer step")
        plt.ylabel("Normalized training loss")
        plt.title("Preference Optimization Loss Descent")
        plt.axhline(1.0, color="black", linewidth=0.8, alpha=0.25)
        plt.legend(frameon=False)
        savefig(fig_dir / "training_po_loss.pdf")
    else:
        plt.close()

    plt.figure(figsize=(8.0, 3.6))
    payload = metrics.get("reward_probe")
    rows = aggregate_log_by_step(payload.get("training_log", [])) if payload else []
    values = [(row["step"], row.get("loss")) for row in rows if as_float(row.get("loss")) is not None]
    if len(values) >= 2:
        xs, ys = zip(*[(step, float(value)) for step, value in values])
        first = next((value for value in ys if value > 0), None)
        if first is not None:
            normalized = [value / first for value in ys]
            plt.plot(xs, normalized, label=label("reward_probe"), color="#F58518", linewidth=1.8)
            plt.xlabel("Optimizer step")
            plt.ylabel("Normalized training loss")
            plt.title("Reward Probe Loss Descent")
            plt.axhline(1.0, color="black", linewidth=0.8, alpha=0.25)
            plt.legend(frameon=False)
            savefig(fig_dir / "training_probe_loss.pdf")
        else:
            plt.close()
    else:
        plt.close()

    plt.figure(figsize=(8.0, 3.6))
    any_line = False
    for method, payload in metrics.items():
        rows = aggregate_log_by_step(payload.get("training_log", []))
        if not rows:
            continue
        key = "pref/reward_pair_accuracy" if method == "reward_probe" else "pref/preference_accuracy"
        values = [(row["step"], row.get(key)) for row in rows if as_float(row.get(key)) is not None]
        if not values:
            continue
        xs, ys = zip(*[(step, float(value)) for step, value in values])
        plt.plot(xs, ys, label=label(method), linewidth=1.8)
        any_line = True
    if not any_line:
        plt.close()
        return
    plt.xlabel("Optimizer step")
    plt.ylabel("Batch pair accuracy")
    plt.ylim(0, 1.0)
    plt.title("Training-Time Pair Accuracy")
    plt.legend(frameon=False)
    savefig(fig_dir / "training_pair_accuracy.pdf")

    plt.figure(figsize=(8.0, 3.6))
    any_line = False
    for method, payload in metrics.items():
        rows = aggregate_log_by_step(payload.get("training_log", []))
        if not rows:
            continue
        key = "pref/reward_margin" if method == "reward_probe" else "pref/margin"
        values = [(row["step"], row.get(key)) for row in rows if as_float(row.get(key)) is not None]
        if not values:
            continue
        xs, ys = zip(*[(step, float(value)) for step, value in values])
        if method == "dpo":
            # DPO margin can be on a different numerical scale because it uses reference-normalized log ratios.
            continue
        plt.plot(xs, ys, label=label(method), linewidth=1.8)
        any_line = True
    if not any_line:
        plt.close()
        return
    plt.xlabel("Optimizer step")
    plt.ylabel("Margin")
    plt.title("Training-Time Margin")
    plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    plt.legend(frameon=False)
    savefig(fig_dir / "training_margin.pdf")


def plot_rewardbench_subsets(metrics: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    if not require_matplotlib():
        return
    methods = [
        method
        for method in metrics
        if method != "reward_probe" and metrics[method].get("rewardbench", {}).get("subset_accuracy")
    ]
    subsets = [
        subset
        for subset in sorted(
            {
                subset
                for method in methods
                for subset in metrics[method].get("rewardbench", {}).get("subset_accuracy", {})
            }
        )
        if any(subset in metrics[method].get("rewardbench", {}).get("subset_accuracy", {}) for method in methods)
    ]
    if not methods or not subsets:
        return
    matrix = []
    for subset in subsets:
        matrix.append(
            [
                as_float(metrics[method].get("rewardbench", {}).get("subset_accuracy", {}).get(subset)) or float("nan")
                for method in methods
            ]
        )
    plt.figure(figsize=(0.95 * len(methods) + 5.0, 0.34 * len(subsets) + 2.5))
    image = plt.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(image, label="Accuracy")
    plt.xticks(range(len(methods)), [label(method) for method in methods], rotation=20)
    plt.yticks(range(len(subsets)), subsets)
    for row_idx, row in enumerate(matrix):
        for col_idx, value in enumerate(row):
            if math.isfinite(value):
                plt.text(col_idx, row_idx, f"{value:.2f}", ha="center", va="center", fontsize=6, color="white")
    plt.title("RewardBench Accuracy Across All Subsets")
    savefig(fig_dir / "rewardbench_all_subsets.pdf")

    # A second, more presentation-friendly view: RDPO relative to the best competing baseline.
    baseline_methods = [method for method in methods if method != "rdpo"]
    rdpo_deltas = []
    for subset in subsets:
        rdpo_value = as_float(metrics.get("rdpo", {}).get("rewardbench", {}).get("subset_accuracy", {}).get(subset))
        baseline_values = [
            as_float(metrics[method].get("rewardbench", {}).get("subset_accuracy", {}).get(subset))
            for method in baseline_methods
        ]
        baseline_values = [value for value in baseline_values if value is not None]
        if rdpo_value is None or not baseline_values:
            continue
        rdpo_deltas.append((subset, rdpo_value - max(baseline_values)))
    if rdpo_deltas:
        rdpo_deltas.sort(key=lambda item: item[1])
        plt.figure(figsize=(7.0, 0.32 * len(rdpo_deltas) + 2.2))
        names = [item[0] for item in rdpo_deltas]
        deltas = [item[1] for item in rdpo_deltas]
        colors = ["#E45756" if value < 0 else "#54A24B" for value in deltas]
        plt.barh(names, deltas, color=colors)
        plt.axvline(0.0, color="black", linewidth=0.8)
        plt.xlabel("RDPO accuracy minus best non-RDPO method")
        plt.title("Where RDPO Wins and Loses on RewardBench")
        savefig(fig_dir / "rewardbench_rdpo_delta.pdf")


def plot_runtime(metrics: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    if not require_matplotlib():
        return
    methods = available_methods_for_metric(metrics, lambda p: p["train"].get("train_runtime"))
    if not methods:
        return
    runtime = [as_float(metrics[method]["train"].get("train_runtime")) or 0.0 for method in methods]
    throughput = [as_float(metrics[method]["train"].get("train_samples_per_second")) or 0.0 for method in methods]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    axes[0].bar([label(method) for method in methods], runtime, color="#54A24B")
    axes[0].set_title("Training Runtime")
    axes[0].set_ylabel("Seconds")
    axes[1].bar([label(method) for method in methods], throughput, color="#B279A2")
    axes[1].set_title("Training Throughput")
    axes[1].set_ylabel("Samples / second")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    savefig(fig_dir / "runtime.pdf")


def plot_rdpo_diagnostics(metrics: Dict[str, Dict[str, Any]], fig_dir: Path) -> None:
    if not require_matplotlib():
        return
    rdpo = metrics.get("rdpo")
    if not rdpo:
        return
    eval_payload = rdpo.get("ultrafeedback", {})
    values = [
        ("Policy acc.", eval_payload.get("preference_accuracy")),
        ("Probe acc.", eval_payload.get("probe_pair_accuracy")),
        ("Policy/probe corr.", eval_payload.get("policy_probe_margin_corr")),
    ]
    values = [(name, as_float(value)) for name, value in values if as_float(value) is not None]
    if not values:
        return
    plt.figure(figsize=(5.6, 3.2))
    names, numbers = zip(*values)
    plt.bar(names, numbers, color=["#4C78A8", "#F58518", "#E45756"][: len(names)])
    plt.ylim(0, 1.0)
    plt.ylabel("Value")
    plt.title("RDPO Teacher--Policy Diagnostics")
    for idx, value in enumerate(numbers):
        plt.text(idx, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)
    savefig(fig_dir / "rdpo_diagnostics.pdf")


def write_manual_metrics_example(path: Path) -> None:
    if path.exists():
        return
    example = {
        "sft": {
            "ultrafeedback": {
                "preference_accuracy": 0.6015,
                "margin": 0.2262,
                "chosen_reward": -1.3399,
                "rejected_reward": -1.5667,
                "loss": 1.2869,
            }
        }
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(example, handle, indent=2)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(Path(args.output_dir))
    fig_dir = ensure_dir(output_dir / "figures")
    table_dir = ensure_dir(output_dir / "tables")
    data_dir = ensure_dir(output_dir / "data")
    write_manual_metrics_example(output_dir / "manual_metrics.example.json")

    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    manual = load_manual_metrics(Path(args.manual_metrics))
    metrics = collect_metrics(Path(args.outputs_dir), Path(args.results_dir), methods, manual)

    with open(data_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    write_result_tables(metrics, table_dir)
    plot_main_results(metrics, fig_dir)
    plot_ultrafeedback(metrics, fig_dir)
    plot_training_curves(metrics, fig_dir)
    plot_rewardbench_subsets(metrics, fig_dir)
    plot_runtime(metrics, fig_dir)
    plot_rdpo_diagnostics(metrics, fig_dir)

    print(f"Wrote report assets to {output_dir}")
    print(f"Metrics JSON: {data_dir / 'metrics.json'}")
    print(f"Tables: {table_dir}")
    print(f"Figures: {fig_dir}")


if __name__ == "__main__":
    main()
