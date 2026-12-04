"""Config loading: YAML files with optional `base:` inheritance and `key.sub=value` overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg: dict, override: str) -> None:
    """Apply one `a.b.c=value` override in place. The value is parsed as YAML (so 5 -> int)."""
    if "=" not in override:
        raise ValueError(f"Override must look like key=value, got {override!r}")
    dotted, raw = override.split("=", 1)
    keys = dotted.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:  # YAML 1.1 reads "2e-4" as a string; we want a float
            value = float(value)
        except ValueError:
            pass
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = deep_merge(base, cfg)
    for ov in overrides:
        apply_override(cfg, ov)
    if cfg.get("arm") not in ("self", "gold"):
        raise ValueError(f"arm must be 'self' or 'gold', got {cfg.get('arm')!r}")
    return cfg


def run_dir(cfg: dict) -> Path:
    return Path(cfg["output_dir"]) / cfg["run_name"]


def round_dir(run: Path, r: int) -> Path:
    return run / f"round_{r}"


def model_path(cfg: dict, run: Path, r: int) -> str:
    """Weights to use *after* round r. Round 0 is the untouched base model."""
    if r == 0:
        return cfg["base_model"]
    return str(round_dir(run, r) / "model")
