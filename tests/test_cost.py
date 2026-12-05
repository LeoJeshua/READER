"""Costs are measured by the runs themselves."""

from __future__ import annotations

import torch

from llm_api_provenance.cost import (
    audit_summary,
    executed_parameters,
    parameter_count,
    timed,
)


class _EarlyExit(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Linear(4, 4)
        self.second = torch.nn.Linear(4, 4)
        self.unused_head = torch.nn.Linear(4, 100)

    def forward(self, values):
        return self.second(self.first(values))


def test_only_executed_parameters_are_counted():
    model = _EarlyExit()
    with executed_parameters(model) as executed:
        model(torch.zeros(2, 4))
        model(torch.zeros(2, 4))  # hooks removed themselves after the first call
    assert executed["parameters"] == 2 * (4 * 4 + 4)
    assert parameter_count(model) == executed["parameters"] + 4 * 100 + 100
    assert not any(module._forward_pre_hooks for module in model.modules())
    with executed_parameters(object()) as nothing:
        pass
    assert nothing["parameters"] == 0


def test_audit_summary_adds_extraction_and_scoring():
    value, seconds = timed(lambda: sum(range(1000)))
    assert value == 499500 and seconds >= 0
    cost = audit_summary(
        {"encoder_parameters": 1000, "seconds_per_response": 0.02},
        trainable_parameters=50,
        fit_seconds=[1.0, 3.0],
        fit_responses=400,
        score_seconds=[0.5, 0.5],
        scored_responses=100,
    )
    assert cost["fit_seconds"] == 2.0 and cost["fit_responses"] == 400
    assert cost["audit_parameters"] == 1050
    assert cost["audit_seconds_per_response"] == 0.02 + 0.01
    cached = audit_summary(
        None,
        trainable_parameters=50,
        fit_seconds=[1.0],
        fit_responses=400,
        score_seconds=[0.5],
        scored_responses=100,
    )
    # Fingerprints from an unknown extraction leave the audit path unreported.
    assert cached["audit_parameters"] is None
    assert cached["audit_seconds_per_response"] is None
