"""Unknown-source rejection: protocol, method adapters and the CLI path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from llm_api_provenance.evaluation.open_set import calibrate_threshold
from llm_api_provenance.features.io import FeatureBatch
from llm_api_provenance.tasks.open_set import evaluate, evaluate_features

KNOWN = ["k-a", "k-b", "k-c"]
CALIBRATION, HELD_OUT = ["u-cal"], ["u-test-1", "u-test-2"]
PROMPTS = [f"p{index:02d}" for index in range(20)]  # four prompts per fold


def _batch(labels: list[str], *, far: bool) -> FeatureBatch:
    rng = np.random.default_rng(len(labels))
    centers = {
        "k-a": [6.0, 0.0],
        "k-b": [0.0, 6.0],
        "k-c": [-6.0, -6.0],
    }
    rows, row_labels, ids = [], [], []
    for label in labels:
        for prompt in PROMPTS:
            center = [0.0, 0.0] if far else centers[label]
            rows.append(np.asarray(center) + rng.normal(0, 0.1, 2))
            row_labels.append(label)
            ids.append(prompt)
    return FeatureBatch(
        features=np.asarray(rows, dtype=np.float32),
        labels=row_labels,
        sample_ids=ids,
        metadata={},
    )


def _run(tmp_path: Path, split: str, **options) -> dict:
    options.setdefault("budgets", (1, 4))
    return evaluate_features(
        _batch(KNOWN, far=False),
        _batch(CALIBRATION + HELD_OUT, far=True),
        tmp_path / split / "report.json",
        tmp_path / split / "artifacts",
        device="cpu",
        calibration_sources=CALIBRATION,
        test_sources=HELD_OUT,
        split=split,
        **options,
    )


def test_train_test_runs_the_rotation_of_the_released_test_split(tmp_path):
    default = _run(tmp_path, "train_test")
    cross = _run(tmp_path, "cross_validation")

    assert [fold["fold"] for fold in default["folds"]] == [0]
    assert [fold["fold"] for fold in cross["folds"]] == [0, 1, 2, 3, 4]
    assert default["folds"][0] == cross["folds"][0]
    fold = default["folds"][0]
    # Three folds train; one fold calibrates; the test fold is scored.
    assert fold["calibration_fold"] == 1 and fold["train_responses"] == 3 * 12
    assert fold["panel_sizes"] == {
        "known_cal": 12,
        "known_test": 12,
        "unknown_cal": 4,
        "unknown_test": 8,
    }
    assert default["test_used_for_calibration"] is False
    for row in default["rows"]:
        assert row["decision_mode"] == "aggregate_then_reject"
        assert row["threshold_rule"] == "unknown_calibration_gt95"
        assert row["known_attribution_accuracy_mean"] == 1.0
        assert row["known_acceptance_mean"] == 1.0
        assert row["unknown_detection_auroc_mean"] == 1.0
        # Rejection itself is not asserted: this toy threshold comes from at
        # most four calibration packets. The rule has its own test below.
        assert 0.0 <= row["unknown_rejection_mean"] <= 1.0
    saved = np.load(tmp_path / "train_test/artifacts/rotation-0-predictions.npz")
    assert set(saved["unknown_test_labels"].tolist()) == set(HELD_OUT)
    assert set(saved["unknown_cal_labels"].tolist()) == set(CALIBRATION)


def test_every_decision_condition_is_reported(tmp_path):
    report = _run(
        tmp_path,
        "train_test",
        scores=("mean_log_support", "bea_log_msp"),
        threshold_rules=("unknown_calibration_gt95", "balanced_calibration"),
        decision_modes=("aggregate_then_reject", "response_majority_vote"),
    )
    conditions = {
        (row["k"], row["decision_mode"], row["score"], row["threshold_rule"])
        for row in report["rows"]
    }
    # Two budgets x (two scores x two rules + majority vote x two rules).
    assert len(conditions) == 2 * (2 * 2 + 2)


def test_protocol_rejects_overlapping_sources_and_bad_budgets(tmp_path):
    known = _batch(KNOWN, far=False)
    unknown = _batch(CALIBRATION + HELD_OUT, far=True)
    common = {
        "classes": KNOWN,
        "known_labels": known.labels,
        "known_ids": known.sample_ids,
        "unknown_labels": unknown.labels,
        "unknown_ids": unknown.sample_ids,
        "fit": lambda train, fold: None,
        "output": tmp_path / "report.json",
        "artifacts_dir": tmp_path / "artifacts",
    }
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(calibration_sources=CALIBRATION, test_sources=CALIBRATION, **common)
    with pytest.raises(ValueError, match="exact multiple of K"):
        _run(tmp_path, "train_test", budgets=(3,))
    with pytest.raises(ValueError, match="threshold rule"):
        _run(tmp_path, "train_test", threshold_rules=("median",))


def test_gt95_threshold_rejects_more_than_95_percent_of_calibration_unknowns():
    known = np.linspace(0.0, 1.0, 200)
    unknown = np.linspace(-1.0, 0.5, 200)
    result = calibrate_threshold(known, unknown, "unknown_calibration_gt95")
    assert result["unknown_rejection"] > 0.95
    assert np.mean(unknown < np.nextafter(result["threshold"], -np.inf)) <= 0.955


def test_llmmap_open_set_on_embedding_panels(tmp_path):
    from llm_api_provenance.methods.llmmap_cli import open_set

    def panel(name: str, classes: list[str], *, far: bool) -> Path:
        root = tmp_path / name
        root.mkdir()
        manifest = {
            "schema_version": 1,
            "protocol": "llmmap_e5_panel_v1",
            "benchmark": "agent",
            "variant": "100-way",
            "classes": classes,
            "prompt_ids": PROMPTS,
            "embedding_dim": 8,
            "max_length": 512,
            "max_response_chars": 650,
            "max_response_tokens": None,
            "embedding_model": "synthetic-e5",
            "complete": True,
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        rng = np.random.default_rng(1)
        responses = rng.normal(0, 0.05, (len(classes), len(PROMPTS), 8))
        if not far:
            for index in range(len(classes)):
                responses[index, :, index] += 3.0
        np.save(root / "query_embeddings.npy", np.zeros((len(PROMPTS), 8), "f4"))
        np.save(root / "response_embeddings.npy", responses.astype("f4"))
        return root

    report = open_set(
        known_cache=panel("known", KNOWN, far=False),
        unknown_cache=panel("unknown", CALIBRATION + HELD_OUT, far=True),
        output=tmp_path / "report.json",
        artifacts_dir=tmp_path / "artifacts",
        device="cpu",
        epochs=1,
        learning_rate=1e-3,
        batch_size=8,
        num_workers=0,
        train_seed=4242,
        calibration_sources=CALIBRATION,
        test_sources=HELD_OUT,
        budgets=(1, 4),
    )
    assert report["complete"] and len(report["folds"]) == 1
    assert report["folds"][0]["panel_sizes"]["unknown_test"] == 8
    assert {row["k"] for row in report["rows"]} == {1, 4}


def _records(labels: list[str], word: dict[str, str]):
    from llm_api_provenance.data.records import ResponseRecord

    return [
        ResponseRecord(
            sample_id=prompt,
            prompt="query",
            response=f"answer {word.get(label, 'other')} {word.get(label, 'other')}",
            label=label,
            model_name=label,
        )
        for label in labels
        for prompt in PROMPTS
    ]


def test_fine_tuned_classifier_closed_and_open_set(tmp_path, tiny_classifier):
    from llm_api_provenance.methods.deberta import open_set, train_and_evaluate

    word = {"k-a": "alpha", "k-b": "beta", "k-c": "gamma"}
    training = {
        "model_name_or_path": str(tiny_classifier),
        "device": "cpu",
        "train_batch_size": 8,
        "eval_batch_size": 16,
        "max_length": 16,
        "epochs": 1,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "warmup_ratio": 0.0,
    }
    closed = train_and_evaluate(
        data_root=tmp_path,
        variant="100-way",
        output_dir=tmp_path / "closed",
        records=_records(KNOWN, word),
        n_splits=5,
        split_seed=42,
        budgets=(1, 4),
        grouping_seeds=(42,),
        **training,
    )
    # The default trains once and scores only the test prompts.
    assert closed["split"] == "train_test" and len(closed["folds"]) == 1
    assert closed["n_scored_responses"] == 12
    assert closed["cost"]["trainable_parameters"] == closed["cost"]["audit_parameters"]
    assert closed["cost"]["fit_seconds"] > 0
    assert closed["cost"]["audit_seconds_per_response"] > 0

    report = open_set(
        known_records=_records(KNOWN, word),
        unknown_records=_records(CALIBRATION + HELD_OUT, word),
        output=tmp_path / "open/report.json",
        artifacts_dir=tmp_path / "open/artifacts",
        calibration_sources=CALIBRATION,
        test_sources=HELD_OUT,
        budgets=(1, 4),
        **training,
    )
    assert report["complete"] and report["n_unknown_test_sources"] == 2
    assert report["folds"][0]["train_responses"] == 36


def test_fine_tuning_uses_single_precision(tiny_classifier):
    """Weights stored in half precision are still fine-tuned in fp32."""
    import torch
    from transformers import BertModel

    from llm_api_provenance.methods.deberta import _FineTuner

    BertModel.from_pretrained(tiny_classifier).half().save_pretrained(tiny_classifier)
    tuner = _FineTuner(
        str(tiny_classifier),
        ["k-a", "k-b"],
        device="cpu",
        train_batch_size=2,
        eval_batch_size=2,
        max_length=16,
        epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        warmup_ratio=0.0,
    )
    texts = ["answer alpha", "answer beta", "answer alpha", "answer beta"]
    model, steps = tuner.fit(texts, np.asarray([0, 1, 0, 1]), 42)
    assert steps == 2
    assert {parameter.dtype for parameter in model.parameters()} == {torch.float32}
    assert np.isfinite(tuner.score(model, texts)).all()


def test_open_set_command_reuses_enrolled_fingerprints(
    tmp_path, monkeypatch, toy_bench
):
    """`provenance open-set` on a mirrored benchmark with a stand-in reader."""
    from llm_api_provenance.framework.cli import main
    from llm_api_provenance.methods import reader

    labels = KNOWN + CALIBRATION + HELD_OUT
    toy_bench(
        sources=labels,
        enrolled=KNOWN,
        prompts=PROMPTS,
        open_set={"unknown_calibration": CALIBRATION, "unknown_test": HELD_OUT},
    )

    extracted = []

    class Reader:
        def __init__(self, settings):
            pass

        def extract(self, records):
            extracted.append({record.label for record in records})
            source = _batch(
                sorted({r.label for r in records}, key=labels.index),
                far=records[0].label not in KNOWN,
            )
            return FeatureBatch(
                features=np.stack([source.features, source.features], axis=1),
                labels=[r.label for r in records],
                sample_ids=[r.sample_id for r in records],
                metadata={"input_form": "ur"},
            )

        def close(self):
            pass

    monkeypatch.setattr(reader, "ProxyReader", Reader)
    config = {
        "schema_version": 1,
        "name": "stand-in",
        "method": "reader",
        "input_form": "ur",
        "task": {"type": "closed_set_multiclass", "mode": "dynamic"},
        "dataset": {
            "name": "agent",
            "root": str(tmp_path / "data"),
            "variant": "100-way",
        },
        "method_options": {"model_name_or_path": "stand-in", "layer": 1},
        "evaluation": {"budgets": [1, 4], "grouping_seeds": [42]},
        "output_root": str(tmp_path / "outputs"),
        "device": "cpu",
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))

    main(["run", "--config", str(path)])
    main(["open-set", "--config", str(path)])
    # The enrolled panel is fingerprinted once; open-set adds only the unknowns.
    assert extracted == [set(KNOWN), set(CALIBRATION + HELD_OUT)]
    run = tmp_path / "outputs/agent/100-way/closed_set_multiclass/dynamic"
    run = run / "reader/stand-in/ur"
    closed = json.loads((run / "report.json").read_text())
    assert closed["cost"]["extraction"]["responses"] == 60
    assert closed["cost"]["trainable_parameters"] == (4 + 1) * 3
    report = json.loads((run / "open_set/report.json").read_text())
    assert report["complete"] and report["method"] == "reader/stand-in"
    assert all(row["unknown_detection_auroc_mean"] == 1.0 for row in report["rows"])

    main(["open-set", "--config", str(path), "--split", "cross_validation"])
    assert len(extracted) == 2
    cross = json.loads((run / "cross_validation/open_set/report.json").read_text())
    assert len(cross["folds"]) == 5
