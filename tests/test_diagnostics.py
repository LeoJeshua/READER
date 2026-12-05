from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from llm_api_provenance.evaluation.protocol import prompt_grouped_folds
from llm_api_provenance.experiments.layers import (
    FEATURE_PROTOCOL,
    evaluate_layer_scan,
    select_layer,
)
from llm_api_provenance.reporting.figures import render_all


def _balanced_panel() -> tuple[list[str], list[str]]:
    labels = []
    sample_ids = []
    for prompt in range(6):
        for label in ("a", "b"):
            labels.append(label)
            sample_ids.append(f"prompt-{prompt}")
    return labels, sample_ids


def test_layer_scan_selects_the_informative_layer(tmp_path: Path) -> None:
    labels, sample_ids = _balanced_panel()
    feature_dir = tmp_path / "layers"
    feature_dir.mkdir()
    shape = (3, len(labels), 2)
    uninformative = np.zeros(shape, dtype=np.float16)
    informative = np.zeros(shape, dtype=np.float16)
    for index, label in enumerate(labels):
        sign = 3.0 if label == "a" else -3.0
        informative[0, index] = (sign, -sign)
        informative[1, index] = (sign, 0.0)
        informative[2, index] = (0.0, sign)
    np.save(feature_dir / "layer-000.npy", uninformative)
    np.save(feature_dir / "layer-001.npy", informative)
    metadata = {
        "protocol": FEATURE_PROTOCOL,
        "complete": True,
        "layer_indices": [0, 1],
        "labels": labels,
        "sample_ids": sample_ids,
    }
    (feature_dir / "metadata.json").write_text(json.dumps(metadata))

    report = evaluate_layer_scan(
        feature_dir,
        tmp_path / "scan/report.json",
        n_splits=3,
        device="cpu",
    )
    assert report["complete"] is True
    # The default scores every layer once, on the held-out test prompts.
    assert report["split"] == "train_test" and report["n_splits"] == 1
    cross = evaluate_layer_scan(
        feature_dir,
        tmp_path / "scan/cross_validation/report.json",
        n_splits=3,
        device="cpu",
        split="cross_validation",
    )
    assert cross["n_splits"] == 3 and cross["best_layers"] == report["best_layers"]
    first_fold = cross["methods"]["dc"]["layers"][1]["folds"][0]
    assert report["methods"]["dc"]["layers"][1]["folds"] == [first_fold]
    assert report["best_layers"]["last"] == 1
    assert report["best_layers"]["dc-ac"] == 1
    assert report["methods"]["dc"]["best"]["accuracy"] == 1.0
    manifest = render_all(tmp_path, tmp_path / "figures")
    assert str(tmp_path / "scan/report.json") in manifest["source_reports"]
    assert any("accuracy--fold.pdf" in row["path"] for row in manifest["files"])


def test_layer_selection_ignores_the_held_out_fold(tmp_path: Path) -> None:
    labels, sample_ids = _balanced_panel()
    test = next(prompt_grouped_folds(sample_ids, 3, 42))[1]
    held_out = np.isin(np.arange(len(labels)), test)
    sign = np.asarray([3.0 if label == "a" else -3.0 for label in labels])
    feature_dir = tmp_path / "layers"
    feature_dir.mkdir()

    def save(layer: int, signal: np.ndarray) -> None:
        store = np.zeros((3, len(labels), 2), dtype=np.float16)
        store[1, :, 0] = signal
        store[2, :, 1] = signal
        np.save(feature_dir / f"layer-{layer:03d}.npy", store)

    save(0, sign)  # the embedding output is never a candidate
    save(1, np.where(held_out, 0.0, sign))  # informative in the training set
    save(2, np.where(held_out, sign, 0.0))  # informative on the test prompts only
    save(3, np.where(held_out, 0.0, sign))  # ties with layer 1
    metadata = {
        "protocol": FEATURE_PROTOCOL,
        "complete": True,
        "layer_indices": [0, 1, 2, 3],
        "labels": labels,
        "sample_ids": sample_ids,
    }
    (feature_dir / "metadata.json").write_text(json.dumps(metadata))

    report = select_layer(
        feature_dir, tmp_path / "scan/selection.json", n_splits=3, device="cpu"
    )
    assert report["candidate_layers"] == [1, 2, 3]
    # Exact ties go to the shallower layer.
    assert report["selected_layers"] == [1]
    by_layer = {row["layer"]: row for row in report["folds"][0]["layers"]}
    assert by_layer[1]["inner_validation_accuracy"] == 1.0
    assert by_layer[2]["inner_validation_accuracy"] < 1.0
    assert json.loads((tmp_path / "scan/selection.json").read_text()) == report

    cross = select_layer(
        feature_dir,
        tmp_path / "scan/cross_validation/selection.json",
        n_splits=3,
        device="cpu",
        split="cross_validation",
    )
    # One choice per held-out fold; the first is the train/test choice.
    assert len(cross["selected_layers"]) == 3
    assert cross["folds"][0] == report["folds"][0]
