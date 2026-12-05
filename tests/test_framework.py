from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from llm_api_provenance.features.io import FeatureBatch, save_features
from llm_api_provenance.framework.config import ExperimentConfig
from llm_api_provenance.framework.runners import execute
from llm_api_provenance.methods.registry import builtin_registry


def config_value(tmp_path, *, form="ur", task="closed_set_multiclass", method="reader"):
    return {
        "schema_version": 1,
        "name": "test",
        "method": method,
        "input_form": form,
        "task": {"type": task, "mode": "dynamic"},
        "dataset": {"name": "custom", "responses": [str(tmp_path / "responses.jsonl")]},
        "output_root": str(tmp_path / "outputs"),
        "evaluation": {"n_splits": 2, "budgets": [1, 2], "grouping_seeds": [42]},
    }


def test_registry_rejects_unsupported_combinations_and_duplicates(tmp_path):
    registry = builtin_registry()
    value = config_value(tmp_path, method="mpt")
    config = ExperimentConfig.from_dict(value)
    with pytest.raises(ValueError, match="does not support"):
        config.validate_method(registry)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.get("reader"))
    for name in registry.names():
        assert callable(registry.get(name).resolve_runner())


def test_config_defaults_to_ur_and_rejects_unknown_forms_modes_and_typos(tmp_path):
    value = config_value(tmp_path)
    value.pop("input_form")
    assert ExperimentConfig.from_dict(value).input_form == "ur"
    value["input_form"] = "response_only"
    with pytest.raises(ValueError, match="input_form"):
        ExperimentConfig.from_dict(value)
    value = config_value(tmp_path, task="identification_binary")
    with pytest.raises(ValueError, match="unknown task"):
        ExperimentConfig.from_dict(value)
    value = config_value(tmp_path)
    value["task"]["mode"] = "typo"
    with pytest.raises(ValueError, match="mode"):
        ExperimentConfig.from_dict(value)
    value = config_value(tmp_path)
    value["input_forms"] = "r"
    with pytest.raises(ValueError, match="unknown"):
        ExperimentConfig.from_dict(value)


@pytest.mark.parametrize("form", ["ur", "r"])
@pytest.mark.parametrize("task", ["closed_set_multiclass"])
def test_config_runs_both_classification_tasks_with_form_provenance(
    tmp_path, form, task
):
    value = config_value(tmp_path, form=form, task=task)
    path = tmp_path / "features.npz"
    labels = [label for label in ("a", "b", "c") for _ in range(8)]
    features = np.random.default_rng(1).normal(size=(24, 2, 4)).astype(np.float32)
    save_features(
        path,
        FeatureBatch(
            features,
            labels,
            [str(i) for _ in range(3) for i in range(8)],
            {"input_form": form},
        ),
    )
    value["method_options"] = {"features": str(path)}
    config = ExperimentConfig.from_dict(value)
    execute(config, builtin_registry())
    saved = json.loads((config.output_dir / "report.json").read_text())
    assert saved["complete"] and saved["input_form"] == form
    assert saved["task"]["type"] == task
    assert config.output_dir.name == form
    assert (
        config.output_dir
        != replace(config, input_form="r" if form == "ur" else "ur").output_dir
    )
    bad = replace(config, input_form="r" if form == "ur" else "ur")
    with pytest.raises(ValueError, match="does not match"):
        execute(bad, builtin_registry())
    assert not (bad.output_dir / "report.json").exists()


def test_external_method_registers_and_executes_without_core_changes(
    tmp_path, monkeypatch
):
    plugin = tmp_path / "example_method.py"
    plugin.write_text("""
from llm_api_provenance.methods.registry import MethodSpec, Capability

def run(config):
    return {"complete": True, "received_form": config.input_form}

def register(registry):
    caps = (Capability("closed_set_multiclass", "dynamic"),)
    registry.register(MethodSpec("example", caps, run))
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = builtin_registry()
    registry.load_plugins(("example_method",), installed=False)
    config = ExperimentConfig.from_dict(
        config_value(tmp_path, method="example", form="r")
    )
    assert execute(config, registry)["received_form"] == "r"


def test_custom_relationship_dataset_runs_registered_method(tmp_path):
    responses = []
    for model, text in (("a", "same answer"), ("b", "same reply"), ("c", "different")):
        for i in range(2):
            responses.append(
                {
                    "sample_id": str(i),
                    "prompt": "query",
                    "response": text,
                    "label": model,
                }
            )
    (tmp_path / "responses.jsonl").write_text("\n".join(map(json.dumps, responses)))
    pairs = [
        {
            "pair_id": str(i),
            "model_a": "a",
            "model_b": "b" if i >= 3 else "c",
            "label": int(i >= 3),
        }
        for i in range(6)
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text("\n".join(map(json.dumps, pairs)))
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps(
            {
                "splits": [
                    {
                        "split_id": 0,
                        "train_pair_ids": ["0", "1", "3", "4"],
                        "test_pair_ids": ["2", "5"],
                    }
                ]
            }
        )
    )
    value = config_value(tmp_path, method="mpt", form="r", task="relationship_binary")
    value["task"]["mode"] = "static"
    value["dataset"].update(pairs=str(pairs_path), splits=str(splits_path))
    value["evaluation"] = {"split_protocol": "pair_disjoint"}
    report = execute(ExperimentConfig.from_dict(value), builtin_registry())
    assert report["methods"]["mpt"]["summary"]["accuracy_mean"] == 1.0


def test_custom_llmmap_panel_alignment_and_rejection():
    from llm_api_provenance.data.records import ResponseRecord
    from llm_api_provenance.methods.llmmap_cli import aligned_records

    records = [
        ResponseRecord(str(i), f"q{i}", f"{label}{i}", label, label)
        for label in ("b", "a")
        for i in (1, 0)
    ]
    classes, ids, prompts, responses = aligned_records(records)
    assert classes == ["a", "b"] and ids == ["0", "1"]
    assert prompts == ["q0", "q1"] and responses == [["a0", "a1"], ["b0", "b1"]]
    with pytest.raises(ValueError, match="different prompt IDs"):
        aligned_records(records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        aligned_records(records + records[:1])


@pytest.mark.parametrize("form", ["ur", "r"])
def test_llmmap_cache_uses_custom_data_and_rejects_stale_inputs(
    tmp_path, monkeypatch, form
):
    from llm_api_provenance.data.records import ResponseRecord
    from llm_api_provenance.methods import llmmap_cli

    calls = []

    class Encoder:
        embedding_dim = 4

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, **kwargs):
            calls.extend(texts)
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setattr(llmmap_cli, "E5Embedder", Encoder)
    records = [
        ResponseRecord(str(i), f"QUERY{i}", f"RESPONSE{label}{i}", label, label)
        for label in ("a", "b")
        for i in range(2)
    ]
    kwargs = dict(
        data_root=tmp_path,
        variant="custom",
        benchmark="custom",
        output_dir=tmp_path / form,
        model_name_or_path="stub",
        device="cpu",
        batch_size=2,
        max_length=32,
        max_response_chars=None,
        max_response_tokens=None,
        local_files_only=True,
        input_form=form,
        records=records,
    )
    first = llmmap_cli.cache_embeddings(**kwargs)
    assert any("QUERY" in text for text in calls) == (form == "ur")
    count = len(calls)
    assert llmmap_cli.cache_embeddings(**kwargs) == first
    assert len(calls) == count
    kwargs["records"] = [replace(records[0], response="changed"), *records[1:]]
    with pytest.raises(ValueError, match="settings differ"):
        llmmap_cli.cache_embeddings(**kwargs)


def test_changed_config_cannot_reuse_experiment_name(tmp_path):
    from llm_api_provenance.methods.registry import Capability, MethodSpec

    registry = builtin_registry()
    registry.register(
        MethodSpec(
            "simple",
            (Capability("closed_set_multiclass", "dynamic"),),
            lambda config: {"complete": True},
        )
    )
    config = ExperimentConfig.from_dict(config_value(tmp_path, method="simple"))
    execute(config, registry)
    with pytest.raises(ValueError, match="configuration changed"):
        execute(replace(config, evaluation={"n_splits": 3}), registry)


def test_config_composition_is_relative_and_detects_cycles(tmp_path):
    import yaml

    from llm_api_provenance.framework.config import load_config

    nested = tmp_path / "runs"
    nested.mkdir()
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(config_value(tmp_path)))
    path = nested / "r.yaml"
    path.write_text(
        "extends: [../base.yaml]\ninput_form: r\nevaluation:\n  n_splits: 3\n"
    )
    config = load_config(path)
    assert config.input_form == "r" and config.evaluation["n_splits"] == 3
    assert config.evaluation["budgets"] == [1, 2]
    (tmp_path / "base.yaml").write_text("extends: [runs/r.yaml]\n")
    with pytest.raises(ValueError, match="cyclic"):
        load_config(path)


def test_method_neutral_report_preserves_metric_aggregation(tmp_path):
    import csv

    from llm_api_provenance.reporting.runs import export_runs, metric_rows

    config = config_value(tmp_path)
    report = {
        "result_schema": 1,
        "complete": True,
        "experiment": config,
        "metrics_across_folds": {"1": {"accuracy_mean": 0.7}},
        "metrics_across_grouping_seeds": {"1": {"accuracy_mean": 0.8}},
    }
    report["metrics"] = metric_rows(report)
    (tmp_path / "report.json").write_text(json.dumps(report))
    output = tmp_path / "summary.csv"
    assert export_runs(tmp_path, output) == 2
    with output.open() as handle:
        rows = list(csv.DictReader(handle))
    assert {(r["aggregation"], float(r["value"])) for r in rows} == {
        ("fold", 0.7),
        ("grouping_seed", 0.8),
    }
    assert {r["input_form"] for r in rows} == {"ur"}


@pytest.mark.parametrize("form", ["ur", "r"])
def test_staged_run_extracts_once_then_evaluates(tmp_path, monkeypatch, form):
    from llm_api_provenance.methods import dna_dynamic

    calls = []

    class Encoder:
        def __init__(self, config):
            self.config = config
            calls.append("init")

        def extract(self, records):
            calls.append("extract")
            return FeatureBatch(
                np.ones((len(records), 4), dtype=np.float32),
                [r.label for r in records],
                [r.sample_id for r in records],
                {"input_form": self.config.input_form},
            )

        def close(self):
            calls.append("close")

    monkeypatch.setattr(dna_dynamic, "SentenceEmbeddingReader", Encoder)
    records = [
        {"sample_id": str(i), "prompt": f"q{i}", "response": "answer", "label": label}
        for label in ("a", "b")
        for i in range(8)
    ]
    (tmp_path / "responses.jsonl").write_text("\n".join(map(json.dumps, records)))
    value = config_value(tmp_path, method="dna_dynamic", form=form)
    value["method_options"] = {"model_name_or_path": "stub"}
    config = ExperimentConfig.from_dict(value)
    registry = builtin_registry()
    execute(config, registry, stage="extract")
    assert not (config.output_dir / "report.json").exists()
    report = execute(config, registry, stage="evaluate")
    assert report["complete"] and report["metrics"]
    assert calls == ["init", "extract", "close"]
    assert (
        json.loads((config.output_dir / "experiment.json").read_text())["device"]
        == "cpu"
    )


def test_report_export_ignores_stale_success_after_failed_rerun(tmp_path):
    from llm_api_provenance.reporting.runs import export_runs

    report = {
        "result_schema": 1,
        "complete": True,
        "experiment": config_value(tmp_path),
        "metrics": [
            {
                "aggregation": "fold",
                "budget": 1,
                "metric": "accuracy_mean",
                "value": 0.5,
            }
        ],
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    for status in (
        {"state": "failed", "stage": "all"},
        {"state": "complete", "stage": "extract"},
    ):
        (tmp_path / "status.json").write_text(json.dumps(status))
        with pytest.raises(ValueError, match="no complete"):
            export_runs(tmp_path, tmp_path / "summary.csv")
