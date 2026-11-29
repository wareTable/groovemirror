"""Strict YAML loaders for the reproducible Phase 3 pipeline."""
from dataclasses import fields
import math
from pathlib import Path

import yaml

from .features.audio import AudioConfig
from .features.patches import PatchConfig


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if type(key) is not str or key in result:
                raise ValueError(f"Expected a unique string key, got {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _load(path: str | Path, keys: set[str]) -> dict:
    try:
        values = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except (yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc
    if type(values) is not dict:
        raise ValueError(f"{path}: expected a YAML mapping")
    if values.keys() != keys:
        raise ValueError(f"{path}: missing {sorted(keys - values.keys())}; "
                         f"unknown {sorted(values.keys() - keys)}")
    return values


def load_audio(path: str | Path) -> AudioConfig:
    return AudioConfig(**_load(path, {field.name for field in fields(AudioConfig)}))


def load_patch(path: str | Path) -> PatchConfig:
    return PatchConfig.from_dict(_load(path, {field.name for field in fields(PatchConfig)}))


def _number(key, value, *, minimum=0, strictly_positive=False) -> float:
    if (type(value) not in (int, float) or not (-math.inf < value < math.inf)
            or value < minimum or (strictly_positive and value == 0)):
        condition = "> 0" if strictly_positive else f">= {minimum}"
        raise ValueError(f"{key} must be a finite number {condition}")
    return float(value)


def load_train(path: str | Path) -> dict:
    values = _load(path, {"seed", "epochs", "batch_size", "selection_tolerance_seconds",
                          "learning_rate", "l2", "threshold_grid"})
    for key, minimum in (("seed", 0), ("epochs", 1), ("batch_size", 1)):
        if type(values[key]) is not int or values[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if values["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    for key in ("selection_tolerance_seconds", "learning_rate", "l2"):
        values[key] = _number(key, values[key], strictly_positive=key != "l2")
    grid = values["threshold_grid"]
    if type(grid) is not list or not grid:
        raise ValueError("threshold_grid must be a nonempty list")
    grid = [_number("threshold_grid", value) for value in grid]
    if grid[-1] > 1 or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("threshold_grid must be strictly increasing in [0, 1]")
    values["threshold_grid"] = grid
    return values


def load_evaluation(path: str | Path) -> dict:
    values = _load(path, {"tolerance_seconds"})
    values["tolerance_seconds"] = _number("tolerance_seconds", values["tolerance_seconds"],
                                         strictly_positive=True)
    return values
