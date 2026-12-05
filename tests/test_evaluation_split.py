"""Train/test is the default; cross-validation reproduces the paper protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from llm_api_provenance.evaluation.protocol import (
    evaluation_folds,
    held_out_rows,
    prompt_grouped_folds,
)
from llm_api_provenance.experiments.stress import evaluate_external
from llm_api_provenance.features.io import FeatureBatch, save_features
from llm_api_provenance.framework.config import ExperimentConfig
from llm_api_provenance.framework.options import resolve_options
from llm_api_provenance.reporting.runs import collect_rows
from llm_api_provenance.tasks.closed_set import evaluate

# SHA-256 of the 100 Agent test prompt IDs published with both benchmarks.
AGENT_TEST_IDS_SHA256 = (
    "ff3e0b3a18e2adb432a7275c7e5ca2c195300ff33cce339b5c71c086f05e38d4"
)


def _panel(*, shift: float = 0.0) -> FeatureBatch:
    labels = ["source-a", "source-b", "source-c"]
    centers = np.asarray([[4.0, 0.0], [0.0, 4.0], [-4.0, -4.0]], dtype=np.float32)
    rng = np.random.default_rng(7)
    features, row_labels, sample_ids = [], [], []
    for prompt in range(25):
        for index, label in enumerate(labels):
            features.append(centers[index] + rng.normal(0, 0.05, 2) + shift)
            row_labels.append(label)
            sample_ids.append(f"prompt-{prompt:02d}")
    return FeatureBatch(
        features=np.asarray(features, dtype=np.float32),
        labels=row_labels,
        sample_ids=sample_ids,
        metadata={},
    )


def _run(tmp_path: Path, split: str | None) -> tuple[dict, Path]:
    artifacts = tmp_path / (split or "default")
    options = {} if split is None else {"split": split}
    report = evaluate(
        _panel(),
        artifacts / "report.json",
        artifacts,
        budgets=(1, 5),
        grouping_seeds=(42, 43),
        n_splits=5,
        split_seed=42,
        device="cpu",
        **options,
    )
    return report, artifacts


def test_train_test_is_default_and_equals_first_cross_validation_fold(tmp_path):
    default, default_dir = _run(tmp_path, None)
    cross, cross_dir = _run(tmp_path, "cross_validation")

    assert default["split"] == "train_test" and len(default["folds"]) == 1
    assert cross["split"] == "cross_validation" and len(cross["folds"]) == 5
    assert default["n_scored_responses"] == 15 and cross["n_scored_responses"] == 75
    assert [p.name for p in (default_dir / "probes").glob("fold-*.npz")] == [
        "fold-0.npz"
    ]
    # Same held-out prompts, same probe, same grouping: identical metrics.
    assert default["metrics_by_fold"]["0"] == cross["metrics_by_fold"]["0"]
    for budget in ("1", "5"):
        first_fold = cross["metrics_across_folds"][budget]["accuracy_by_fold"][0]
        assert default["metrics_across_grouping_seeds"][budget][
            "accuracy_mean"
        ] == pytest.approx(first_fold)
    with np.load(default_dir / "oof_log_posteriors.npz", allow_pickle=True) as scored:
        assert scored["log_posteriors"].shape == (15, 3)
        assert set(scored["fold_assignments"].tolist()) == {0}
        held_out = set(scored["sample_ids"].tolist())
    _train, test = evaluation_folds(_panel().sample_ids)[0]
    assert held_out == {_panel().sample_ids[index] for index in test}


def test_single_probe_external_evaluation(tmp_path):
    _report, artifacts = _run(tmp_path, "train_test")
    external = tmp_path / "external.npz"
    save_features(external, _panel(shift=0.01))

    matched = evaluate_external(
        external,
        artifacts / "probes",
        tmp_path / "matched.json",
        protocol="prompt_matched_out_of_fold",
        budgets=(1,),
        grouping_seeds=(42,),
    )
    # Only the test prompts are scored by the train/test probe.
    assert matched["enrollment_models"] == 1
    assert matched["metrics_by_fold"].keys() == {"0"}
    assert matched["metrics_across_grouping_seeds"]["1"]["accuracy_mean"] > 0.9

    unseen = evaluate_external(
        external,
        artifacts / "probes",
        tmp_path / "unseen.json",
        protocol="fold_model_ensemble",
        budgets=(1, 5),
        grouping_seeds=(42,),
    )
    assert unseen["reporting"] == "metrics_across_grouping_seeds"
    assert unseen["metrics_across_grouping_seeds"]["5"]["accuracy_mean"] > 0.9


def test_split_helpers_reject_incomplete_cross_validation():
    assignments = np.asarray([0, 0, -1, -1])
    assert held_out_rows(assignments, "train_test").tolist() == [0, 1]
    with pytest.raises(AssertionError, match="incomplete"):
        held_out_rows(assignments, "cross_validation")
    with pytest.raises(ValueError, match="split must be"):
        evaluation_folds(["a", "b"], split="holdout")


def test_released_test_prompts_are_the_first_fold():
    ids = [f"rand-{index:06d}" for index in range(500)]
    _train, test = next(prompt_grouped_folds(ids, 5, 42))
    held_out = sorted(ids[index] for index in test)
    assert len(held_out) == 100
    digest = hashlib.sha256("\n".join(held_out).encode()).hexdigest()
    assert digest == AGENT_TEST_IDS_SHA256
    manifest = Path(__file__).resolve().parents[1] / "data/READER-Bench/manifest.json"
    if manifest.is_file():  # present after `provenance data download`
        published = json.loads(manifest.read_text())["split"]["test_sample_ids"]
        assert published == held_out


def _config(tmp_path, **evaluation):
    return ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "name": "test",
            "method": "reader",
            "input_form": "ur",
            "task": {"type": "closed_set_multiclass", "mode": "dynamic"},
            "dataset": {"name": "custom", "responses": ["responses.jsonl"]},
            "output_root": str(tmp_path),
            "method_options": {"features": "features.npz"},
            "evaluation": evaluation,
        }
    )


def test_cross_validation_runs_use_their_own_output_directory(tmp_path):
    default = _config(tmp_path)
    cross = _config(tmp_path, split="cross_validation")
    assert resolve_options(default)[1]["split"] == "train_test"
    assert default.output_dir == default.run_dir == cross.run_dir
    assert cross.output_dir == cross.run_dir / "cross_validation"
    with pytest.raises(ValueError, match="split"):
        resolve_options(_config(tmp_path, split="holdout"))


def test_reports_of_different_splits_are_not_mixed(tmp_path):
    for split in ("train_test", "cross_validation"):
        run = tmp_path / split
        run.mkdir()
        report = {
            "result_schema": 1,
            "complete": True,
            "split": split,
            "experiment": {
                "dataset": {"name": "agent", "variant": "100-way"},
                "task": {"type": "closed_set_multiclass", "mode": "dynamic"},
                "method": "reader",
                "name": "test",
                "input_form": "ur",
            },
            "metrics": [
                {"aggregation": "fold", "budget": 1, "metric": "accuracy_mean",
                 "value": 0.5}
            ],
        }
        (run / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="--split"):
        collect_rows(tmp_path)
    rows = collect_rows(tmp_path, "train_test")
    assert [row["split"] for row in rows] == ["train_test"]
