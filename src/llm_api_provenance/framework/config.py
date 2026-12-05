"""Validated experiment configuration shared by all provenance methods."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from llm_api_provenance.inputs import DEFAULT_INPUT_FORM, INPUT_FORMS
from llm_api_provenance.methods.registry import MODES, TASK_TYPES, MethodRegistry
from llm_api_provenance.paths import CACHE_ROOT, OUTPUT_ROOT, run_directory


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with string keys")
    return dict(value)


def _keys(value: dict, allowed: set[str], name: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown {name} fields: {sorted(unknown)}")


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]*", value
    ):
        raise ValueError(f"{name} must be a path-safe identifier")
    return value


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: Path = Path("data")
    variant: str | None = None
    responses: tuple[Path, ...] = ()
    pairs: Path | None = None
    splits: Path | None = None


@dataclass(frozen=True)
class TaskConfig:
    type: str
    mode: str

    def __post_init__(self) -> None:
        if self.type not in TASK_TYPES or self.mode not in MODES:
            raise ValueError(f"unknown task or mode: {self.type}/{self.mode}")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    method: str
    input_form: str
    task: TaskConfig
    dataset: DatasetConfig
    method_options: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    output_root: Path = OUTPUT_ROOT
    cache_root: Path = CACHE_ROOT
    device: str = "cpu"
    plugins: tuple[str, ...] = ()

    @property
    def run_dir(self) -> Path:
        """Split-independent run directory; extracted features live here."""
        return run_directory(
            self.output_root,
            dataset=self.dataset.name,
            variant=self.dataset.variant,
            task=self.task.type,
            mode=self.task.mode,
            method=self.method,
            name=self.name,
            input_form=self.input_form,
        )

    @property
    def output_dir(self) -> Path:
        """Reports and fitted models; cross-validation never overwrites train/test."""
        if self.evaluation.get("split") == "cross_validation":
            return self.run_dir / "cross_validation"
        return self.run_dir

    @property
    def cache_dir(self) -> Path:
        return run_directory(
            self.cache_root,
            dataset=self.dataset.name,
            variant=self.dataset.variant,
            task=self.task.type,
            mode=self.task.mode,
            method=self.method,
            name=self.name,
            input_form=self.input_form,
        )

    def validate_method(self, registry: MethodRegistry) -> None:
        method = registry.get(self.method)
        if not method.supports(self.task.type, self.task.mode, self.input_form):
            raise ValueError(
                f"{self.method} does not support "
                f"{self.task.type}/{self.task.mode}/{self.input_form}"
            )
        method.validate(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ExperimentConfig:
        value = _mapping(value, "experiment")
        _keys(
            value,
            {
                "schema_version",
                "name",
                "method",
                "input_form",
                "task",
                "dataset",
                "method_options",
                "evaluation",
                "output_root",
                "cache_root",
                "device",
                "plugins",
            },
            "experiment",
        )
        if value.get("schema_version") != 1:
            raise ValueError("schema_version must be 1")
        for key in ("name", "method", "task", "dataset"):
            if key not in value:
                raise ValueError(f"missing experiment field: {key}")
        input_form = value.get("input_form", DEFAULT_INPUT_FORM)
        if input_form not in INPUT_FORMS:
            raise ValueError("input_form must be ur or r")
        task = _mapping(value["task"], "task")
        _keys(task, {"type", "mode"}, "task")
        if not {"type", "mode"} <= task.keys():
            raise ValueError("task requires type and mode")
        dataset = _mapping(value["dataset"], "dataset")
        _keys(
            dataset,
            {"name", "root", "variant", "responses", "pairs", "splits"},
            "dataset",
        )
        dataset["name"] = _identifier(dataset.get("name"), "dataset.name")
        if dataset.get("variant") is not None:
            dataset["variant"] = _identifier(dataset["variant"], "dataset.variant")
        for key in ("root", "pairs", "splits"):
            if key in dataset and dataset[key] is not None:
                dataset[key] = Path(dataset[key])
        responses = dataset.get("responses", [])
        if not isinstance(responses, list) or not all(
            isinstance(p, str) for p in responses
        ):
            raise ValueError("dataset.responses must be a list of paths")
        dataset["responses"] = tuple(Path(p) for p in responses)
        plugins = value.get("plugins", [])
        if not isinstance(plugins, list) or not all(
            isinstance(p, str) for p in plugins
        ):
            raise ValueError("plugins must be a list of importable module names")
        return cls(
            name=_identifier(value["name"], "name"),
            method=_identifier(value["method"], "method"),
            input_form=input_form,
            task=TaskConfig(**task),
            dataset=DatasetConfig(**dataset),
            method_options=_mapping(value.get("method_options", {}), "method_options"),
            evaluation=_mapping(value.get("evaluation", {}), "evaluation"),
            output_root=Path(value.get("output_root", OUTPUT_ROOT)),
            cache_root=Path(value.get("cache_root", CACHE_ROOT)),
            device=str(value.get("device", "cpu")),
            plugins=tuple(plugins),
        )


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config_mapping(path: Path, *, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Compose YAML mappings; include paths are relative to the declaring file."""
    path = path.resolve()
    if path in _stack:
        raise ValueError(f"cyclic configuration include: {path}")
    payload = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))
    includes = payload.pop("extends", [])
    if not isinstance(includes, list) or not all(isinstance(p, str) for p in includes):
        raise ValueError("extends must be a list of configuration paths")
    merged: dict[str, Any] = {}
    for include in includes:
        merged = _merge(
            merged, load_config_mapping(path.parent / include, _stack=(*_stack, path))
        )
    return _merge(merged, payload)


def load_config(path: Path) -> ExperimentConfig:
    """Data paths use the working directory; includes use the YAML directory."""
    return ExperimentConfig.from_dict(load_config_mapping(path))


def load_run(run_dir: Path, *, device: str | None = None) -> ExperimentConfig:
    """Resume the exact recorded experiment without reconstructing defaults."""
    value = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
    config = ExperimentConfig.from_dict({"schema_version": 1, **value})
    if config.output_dir.resolve() != run_dir.resolve():
        raise ValueError(
            "run directory does not match its saved experiment configuration"
        )
    return replace(config, device=device) if device is not None else config
