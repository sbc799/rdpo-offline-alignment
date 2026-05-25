from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def method_output_dir(cfg: Dict[str, Any], method: str) -> Path:
    return Path(cfg["paths"]["output_dir"]) / "adapters" / method


def method_result_dir(cfg: Dict[str, Any], model_name: str) -> Path:
    return Path(cfg["paths"]["result_dir"]) / model_name
