from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from llm_api_provenance.reporting.confusion import normalized_confusion
from llm_api_provenance.reporting.figures import render_capabilities


def test_confusion_reconstruction_preserves_fold_local_groups(
    tmp_path: Path,
) -> None:
    labels = np.asarray([0, 0, 1, 1, 0, 0, 1, 1])
    folds = np.asarray([0, 0, 0, 0, 1, 1, 1, 1])
    logp = np.full((8, 2), -5.0, dtype=np.float32)
    logp[np.arange(8), labels] = -0.01
    archive = tmp_path / "oof.npz"
    np.savez_compressed(
        archive,
        log_posteriors=logp,
        labels=labels,
        classes=np.asarray(["a", "b"], dtype=object),
        fold_assignments=folds,
    )
    matrix, classes = normalized_confusion(archive, budget=2, grouping_seed=42)
    assert classes == ["a", "b"]
    assert matrix == pytest.approx(np.eye(2))


def test_capability_correlations_separate_imported_and_fresh_observations(tmp_path):
    capabilities = tmp_path / "capabilities.yaml"
    capabilities.write_text("benchmark:\n  scores: {model-a: 0.5, model-b: 0.9}\n")
    rows = [
        {
            "method": "reader",
            "name": name,
            "metric": "accuracy_mean",
            "aggregation": "grouping_seed",
            "budget": 1,
            "dataset": "agent",
            "variant": "100-way",
            "input_form": "ur",
            "component": "dc-ac",
            "split_protocol": "prompt_grouped_v1",
            "origin": origin,
            "value": value,
        }
        for origin in ("run", "paper_snapshot")
        for name, value in (("model-a", 0.6), ("model-b", 0.8))
    ]
    render_capabilities(rows, capabilities, tmp_path)
    report = json.loads((tmp_path / "capability_correlations.json").read_text())
    assert len(report["correlations"]) == 2
    assert {r["n"] for r in report["correlations"]} == {2}
