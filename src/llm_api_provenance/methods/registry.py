"""Capability registration without importing heavyweight model implementations."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

TASK_TYPES = frozenset({"relationship_binary", "closed_set_multiclass"})
MODES = frozenset({"static", "dynamic"})


@dataclass(frozen=True)
class Capability:
    task: str
    mode: str
    input_forms: tuple[str, ...] = ("ur", "r")

    def __post_init__(self) -> None:
        if self.task not in TASK_TYPES or self.mode not in MODES:
            raise ValueError(f"unknown task or mode: {self.task}/{self.mode}")
        if not self.input_forms or set(self.input_forms) - {"ur", "r"}:
            raise ValueError("capabilities must declare input forms ur and/or r")


@dataclass(frozen=True)
class MethodSpec:
    name: str
    capabilities: tuple[Capability, ...]
    runner: str | Callable[..., Any]
    description: str = ""
    validator: str | Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", self.name):
            raise ValueError("method name must be a lowercase path-safe identifier")
        if not self.capabilities:
            raise ValueError("method must declare its supported tasks")
        if not callable(self.runner) and (
            not isinstance(self.runner, str) or ":" not in self.runner
        ):
            raise ValueError("runner must be callable or module:function")

    def supports(self, task: str, mode: str, input_form: str) -> bool:
        return any(
            c.task == task and c.mode == mode and input_form in c.input_forms
            for c in self.capabilities
        )

    def resolve_runner(self) -> Callable[..., Any]:
        if callable(self.runner):
            return self.runner
        module, attribute = self.runner.split(":", 1)
        runner = getattr(importlib.import_module(module), attribute)
        if not callable(runner):
            raise TypeError(f"method {self.name} runner is not callable")
        return runner

    def validate(self, config) -> None:
        if self.validator is None:
            return
        validator = self.validator
        if isinstance(validator, str):
            module, attribute = validator.split(":", 1)
            validator = getattr(importlib.import_module(module), attribute)
        validator(config)


class MethodRegistry:
    def __init__(self) -> None:
        self._methods: dict[str, MethodSpec] = {}

    def register(self, method: MethodSpec) -> None:
        if not isinstance(method, MethodSpec):
            raise TypeError("register expects MethodSpec")
        if method.name in self._methods:
            raise ValueError(f"method already registered: {method.name}")
        self._methods[method.name] = method

    def get(self, name: str) -> MethodSpec:
        try:
            return self._methods[name]
        except KeyError as error:
            raise ValueError(
                f"unknown method {name!r}; available: {', '.join(self.names())}"
            ) from error

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._methods))

    def load_plugins(
        self, modules: tuple[str, ...] = (), *, installed: bool = True
    ) -> None:
        """Plugins export register(registry); entry points use the same callable."""
        if installed:
            for entry in sorted(
                entry_points(group="llm_api_provenance.methods"), key=lambda e: e.name
            ):
                entry.load()(self)
        for module in modules:
            importlib.import_module(module).register(self)


def builtin_registry() -> MethodRegistry:
    registry = MethodRegistry()
    dynamic = (Capability("closed_set_multiclass", "dynamic"),)
    static = (Capability("relationship_binary", "static"),)
    runners = "llm_api_provenance.framework.runners:"
    for name, capabilities, runner in (
        ("reader", dynamic + static, "run_reader"),
        ("dna_dynamic", dynamic, "run_dna_dynamic"),
        ("dna_static", static, "run_dna_static"),
        ("deberta", dynamic[:1], "run_deberta"),
        ("llmmap", dynamic[:1], "run_llmmap"),
        (
            "mpt",
            (Capability("relationship_binary", "static", ("r",)),),
            "run_response_similarity",
        ),
        (
            "phylolm",
            (Capability("relationship_binary", "static", ("r",)),),
            "run_response_similarity",
        ),
    ):
        registry.register(
            MethodSpec(
                name,
                capabilities,
                runners + runner,
                validator="llm_api_provenance.framework.options:validate_config",
            )
        )
    return registry
