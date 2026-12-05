"""Cost bookkeeping recorded by the experiments themselves.

Every run reports what it spent while producing its result: the time and
executed parameters of fingerprint extraction, the time and size of the fitted
classifier, and the time to score held-out responses. No separate profiling
pass is needed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar

T = TypeVar("T")


def _synchronize() -> None:
    import torch

    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def timed(function: Callable[[], T]) -> tuple[T, float]:
    """Run ``function`` and return its result with the elapsed wall seconds."""
    _synchronize()
    start = time.perf_counter()
    value = function()
    _synchronize()
    return value, time.perf_counter() - start


def parameter_count(model: Any, *, trainable: bool = False) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable or parameter.requires_grad
    )


@contextmanager
def executed_parameters(model: Any) -> Iterator[dict[str, int]]:
    """Count the parameters of modules that run at least once in the block.

    Layers above an early-exit readout layer and unused output heads are
    therefore excluded. Each hook removes itself after its first call.
    """
    touched: dict[int, int] = {}
    handles: dict[int, Any] = {}
    result: dict[str, int] = {}

    def record(module: Any, _inputs: Any) -> None:
        for parameter in module.parameters(recurse=False):
            touched[id(parameter)] = parameter.numel()
        handle = handles.pop(id(module), None)
        if handle is not None:
            handle.remove()

    if hasattr(model, "modules"):
        for module in model.modules():
            handles[id(module)] = module.register_forward_pre_hook(record)
    try:
        yield result
    finally:
        for handle in handles.values():
            handle.remove()
        result["parameters"] = sum(touched.values())


def per_response(seconds: float | None, responses: int) -> float | None:
    return None if seconds is None or responses < 1 else seconds / responses


def audit_summary(
    extraction: dict[str, Any] | None,
    *,
    trainable_parameters: int,
    fit_seconds: list[float],
    fit_responses: int,
    score_seconds: list[float],
    scored_responses: int,
) -> dict[str, Any]:
    """Combine the stages of one run into the reported cost profile."""
    encoder = (extraction or {}).get("encoder_parameters")
    extraction_rate = (extraction or {}).get("seconds_per_response")
    score_rate = per_response(sum(score_seconds), scored_responses)
    return {
        "extraction": extraction,
        "trainable_parameters": int(trainable_parameters),
        "fit_seconds": float(sum(fit_seconds) / len(fit_seconds)),
        "fit_seconds_by_fold": [float(value) for value in fit_seconds],
        "fit_responses": int(fit_responses),
        "score_seconds_per_response": score_rate,
        # Parameters and time on the path from a response to its source scores.
        "audit_parameters": (
            None if encoder is None else int(encoder + trainable_parameters)
        ),
        "audit_seconds_per_response": (
            None
            if extraction_rate is None or score_rate is None
            else float(extraction_rate + score_rate)
        ),
    }
