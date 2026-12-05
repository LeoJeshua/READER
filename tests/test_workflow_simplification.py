"""Configuration-to-evaluation-to-figure regression tests, using small CPU panels."""

import csv
import json
import runpy
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from llm_api_provenance.features.io import FeatureBatch, save_features
from llm_api_provenance.framework.cli import COMMAND_MODULES, main
from llm_api_provenance.framework.config import ExperimentConfig, load_config, load_run
from llm_api_provenance.framework.runners import execute
from llm_api_provenance.methods.registry import builtin_registry
from llm_api_provenance.reporting.figures import render_all

ROOT = Path(__file__).resolve().parents[1]


def panel(form):
    labels = [label for label in ("a", "b", "c") for _ in range(8)]
    data = np.random.default_rng(7).normal(size=(24, 2, 4)).astype(np.float32)
    data += np.repeat(np.arange(3), 8)[:, None, None] * 3
    return FeatureBatch(
        data, labels, [str(i) for _ in range(3) for i in range(8)], {"input_form": form}
    )


def config(tmp_path, form="ur"):
    return ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "name": "reader-test",
            "method": "reader",
            "input_form": form,
            "dataset": {
                "name": "custom",
                "responses": [str(tmp_path / "responses.jsonl")],
            },
            "task": {"type": "closed_set_multiclass", "mode": "dynamic"},
            "method_options": {
                "model_name_or_path": "stub",
                "layer": 1,
                "early_exit": True,
            },
            "evaluation": {"budgets": [1, 2], "n_splits": 2, "grouping_seeds": [42]},
            "device": "cpu",
            "output_root": str(tmp_path / "outputs"),
        }
    )


@pytest.mark.parametrize("form", ["ur", "r"])
def test_saved_run_evaluates_without_rebuilding_extraction_defaults(
    tmp_path, monkeypatch, form
):
    from llm_api_provenance.methods import reader

    calls = []
    batch = panel(form)
    records = [
        {"sample_id": i, "label": label, "prompt": "query", "response": "answer"}
        for i, label in zip(batch.sample_ids, batch.labels, strict=True)
    ]
    (tmp_path / "responses.jsonl").write_text("\n".join(map(json.dumps, records)))

    class Reader:
        def __init__(self, settings):
            calls.append(settings)

        def extract(self, records):
            assert len(records) == len(batch.labels)
            return batch

        def close(self):
            pass

    monkeypatch.setattr(reader, "ProxyReader", Reader)
    value = config(tmp_path, form)
    # The extraction device is recorded, but the fake encoder never allocates a GPU.
    value = replace(value, device="cuda")
    payload = json.loads(json.dumps(asdict(value), default=str))
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"schema_version": 1, **payload}))
    main(["run", "--config", str(path), "--stage", "extract"])
    main(["run", "--run-dir", str(value.output_dir), "--device", "cpu"])
    assert len(calls) == 1 and calls[0].early_exit is True
    restored = load_run(value.output_dir)
    assert restored.method_options == value.method_options and restored.device == "cpu"
    report = json.loads((value.output_dir / "report.json").read_text())
    assert report["complete"] and report["input_form"] == form
    assert report["metrics"] and report["feature_source"].endswith("features.npz")
    assert (value.output_dir / "artifacts/oof_log_posteriors.npz").exists()


@pytest.mark.parametrize(
    "section,values,match",
    [
        ("evaluation", {"n_split": 2}, "unknown evaluation"),
        ("evaluation", {"component": "dc"}, "unknown evaluation"),
        ("evaluation", {"budgets": []}, "budgets"),
        ("evaluation", {"n_splits": True}, "n_splits"),
        ("method_options", {"batch_size": 0}, "batch_size"),
        ("method_options", {"early_exit": "false"}, "early_exit"),
        ("method_options", {"dtype": "auto"}, "dtype"),
    ],
)
def test_invalid_options_fail_before_resolving_runner(
    tmp_path, monkeypatch, section, values, match
):
    from llm_api_provenance.methods.registry import MethodSpec

    def unexpected(*args):
        pytest.fail("invalid configuration reached the model runner")

    monkeypatch.setattr(MethodSpec, "resolve_runner", unexpected)
    current = config(tmp_path)
    current = replace(current, **{section: {**getattr(current, section), **values}})
    with pytest.raises(ValueError, match=match):
        execute(current, builtin_registry())
    assert not current.output_dir.exists()


def test_paper_presets_share_names_options_and_supported_forms():
    registry = builtin_registry()
    coverage = set()
    for path in (ROOT / "configs/paper").rglob("*.yaml"):
        current = load_config(path)
        current.validate_method(registry)
        coverage.add((current.method, current.input_form))
    assert coverage == {
        (method, form)
        for method in registry.names()
        for form in (("r",) if method in {"mpt", "phylolm"} else ("ur", "r"))
    }
    for form in ("ur", "r"):
        example = load_config(ROOT / f"configs/runs/reader-agent-{form}.yaml")
        paper = load_config(ROOT / f"configs/paper/agent/reader-qwen35_9b-{form}.yaml")
        assert example == paper
    ur = load_config(ROOT / "configs/runs/reader-agent-ur.yaml")
    r = load_config(ROOT / "configs/runs/reader-agent-r.yaml")
    assert replace(ur, input_form="r") == r


@pytest.mark.parametrize("command", sorted(COMMAND_MODULES))
def test_unified_subcommand_help_preserves_argv(command, monkeypatch):
    original = ["embedding-application", "unrelated-argument"]
    monkeypatch.setattr(sys, "argv", original)
    with pytest.raises(SystemExit) as error:
        main([command, "--help"])
    assert error.value.code == 0
    assert sys.argv is original


def test_configured_runs_render_forms_components_and_statistics(tmp_path):
    for form in ("ur", "r"):
        features = tmp_path / f"features-{form}.npz"
        save_features(features, panel(form))
        for component in ("dc", "ac", "dc-ac"):
            current = replace(
                config(tmp_path, form),
                name=f"reader-{component}",
                method_options={"features": str(features), "component": component},
            )
            execute(current, builtin_registry())
    figures = tmp_path / "figures"
    manifest = render_all(tmp_path / "outputs", figures)
    assert len(manifest["source_reports"]) == 6
    with (figures / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["input_form"] for row in rows} == {"ur", "r"}
    assert {row["component"] for row in rows} == {"dc", "ac", "dc-ac"}
    assert {row["aggregation"] for row in rows} == {"fold", "grouping_seed", "cost"}
    pdfs = [
        figures / file["path"]
        for file in manifest["files"]
        if file["path"].endswith(".pdf")
    ]
    assert pdfs and all(path.read_bytes().startswith(b"%PDF") for path in pdfs)
    assert (figures / "endpoints.csv").exists()


def test_bench_workflow_reuses_reader_features_for_all_splits(tmp_path, monkeypatch):
    from llm_api_provenance.framework import runners

    path = ROOT / "configs/paper/bench-a/reader-qwen35_9b-r.yaml"
    calls = []
    monkeypatch.setattr(
        runners, "execute", lambda config, registry, **kw: calls.append((config, kw))
    )
    monkeypatch.setattr(
        sys, "argv", ["bench_a", "--config", str(path), "--device", "cpu"]
    )
    runpy.run_path(str(ROOT / "workflows/bench_a.py"), run_name="__main__")
    assert len(calls) == 10
    extraction = [
        (current, kw) for current, kw in calls if kw.get("stage") == "extract"
    ]
    assert len(extraction) == 1
    reports = [
        (current.evaluation["split_protocol"], current.method_options["component"])
        for current, kw in calls
        if kw.get("stage") != "extract"
    ]
    assert set(reports) == {
        (protocol, component)
        for protocol in ("pair_disjoint", "model_disjoint", "family_disjoint")
        for component in ("dc", "ac", "dc-ac")
    }


def test_static_dna_encodes_once_then_reuses_vectors_and_renders_pairs(
    tmp_path, monkeypatch
):
    from llm_api_provenance.methods import dna_dynamic

    calls = []

    class Encoder:
        def __init__(self, settings):
            self.settings = settings
            calls.append(settings.input_form)

        def extract(self, records):
            # Bench-A retains empty response cases; extraction must receive them.
            assert any(record.response == "" for record in records)
            values = [
                [0.0, 1.0] if record.label != "c" else [10.0, -1.0]
                for record in records
            ]
            return FeatureBatch(
                np.asarray(values, dtype=np.float32),
                [r.label for r in records],
                [r.sample_id for r in records],
                {"input_form": self.settings.input_form},
            )

        def close(self):
            pass

    monkeypatch.setattr(dna_dynamic, "SentenceEmbeddingReader", Encoder)
    responses = [
        {
            "sample_id": str(i),
            "prompt": "query",
            "response": "" if i == 0 else label,
            "label": label,
        }
        for label in ("a", "b", "c")
        for i in range(2)
    ]
    response_path = tmp_path / "responses.jsonl"
    response_path.write_text("\n".join(map(json.dumps, responses)))
    pairs = [
        {
            "pair_id": str(i),
            "model_a": "a",
            "model_b": "b" if i >= 3 else "c",
            "label": int(i >= 3),
        }
        for i in range(6)
    ]
    pair_path = tmp_path / "pairs.jsonl"
    pair_path.write_text("\n".join(map(json.dumps, pairs)))
    split_path = tmp_path / "splits.json"
    split_path.write_text(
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
    for form in ("ur", "r"):
        payload = {
            "schema_version": 1,
            "name": "dna",
            "method": "dna_static",
            "input_form": form,
            "dataset": {
                "name": "custom",
                "responses": [str(response_path)],
                "pairs": str(pair_path),
                "splits": str(split_path),
            },
            "task": {"type": "relationship_binary", "mode": "static"},
            "method_options": {"model_name_or_path": "stub", "n_components": 4},
            "device": "cpu",
            "output_root": str(tmp_path / "outputs"),
        }
        path = tmp_path / f"dna-{form}.yaml"
        path.write_text(yaml.safe_dump(payload))
        monkeypatch.setattr(sys, "argv", ["bench_a", "--config", str(path)])
        runpy.run_path(str(ROOT / "workflows/bench_a.py"), run_name="__main__")
    assert calls == ["ur", "r"]
    manifest = render_all(tmp_path / "outputs", tmp_path / "figures")
    assert len(manifest["source_reports"]) == 6
    with (tmp_path / "figures/metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {row["split_protocol"] for row in rows} == {
        "pair_disjoint",
        "model_disjoint",
        "family_disjoint",
    }
    assert {row["aggregation"] for row in rows} == {"pair_split"}
    assert {
        float(row["value"]) for row in rows if row["metric"] == "accuracy_mean"
    } == {1.0}


def test_validation_does_not_import_model_libraries(tmp_path):
    import subprocess

    script = """
import sys
from pathlib import Path
from llm_api_provenance.framework.config import load_config
from llm_api_provenance.methods.registry import builtin_registry
registry = builtin_registry()
for path in Path('configs/paper').rglob('*.yaml'):
    load_config(path).validate_method(registry)
assert not {'torch', 'transformers', 'sentence_transformers'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)


def test_bench_workflow_can_start_from_an_existing_reader_archive(
    tmp_path, monkeypatch
):
    from llm_api_provenance.framework import runners

    current = load_config(ROOT / "configs/paper/bench-a/reader-qwen35_9b-r.yaml")
    current = replace(
        current,
        output_root=tmp_path / "outputs",
        method_options={"features": str(tmp_path / "existing.npz")},
    )
    path = tmp_path / "cached.yaml"
    payload = json.loads(json.dumps(asdict(current), default=str))
    path.write_text(yaml.safe_dump({"schema_version": 1, **payload}))
    calls = []
    monkeypatch.setattr(
        runners, "execute", lambda config, registry, **kw: calls.append((config, kw))
    )
    monkeypatch.setattr(sys, "argv", ["bench_a", "--config", str(path)])
    runpy.run_path(str(ROOT / "workflows/bench_a.py"), run_name="__main__")
    assert len(calls) == 9
    assert not any(kw.get("stage") == "extract" for _, kw in calls)
    assert {config.method_options["features"] for config, _ in calls} == {
        str(tmp_path / "existing.npz")
    }


def test_capability_correlations_keep_forms_separate(tmp_path):
    from llm_api_provenance.reporting.figures import render_capabilities

    path = tmp_path / "capabilities.yaml"
    path.write_text(
        yaml.safe_dump({"mmlu_pro": {"scores": {"a": 0.2, "b": 0.5, "c": 0.8}}})
    )
    rows = [
        {
            "method": "reader",
            "name": name,
            "input_form": form,
            "component": "dc-ac",
            "dataset": "agent",
            "variant": "100-way",
            "origin": "run",
            "split_protocol": "prompt_grouped_v1",
            "budget": 1,
            "metric": "accuracy_mean",
            "aggregation": "grouping_seed",
            "value": value,
        }
        for form in ("ur", "r")
        for name, value in zip(("a", "b", "c"), (0.6, 0.8, 0.9), strict=True)
    ]
    files = render_capabilities(rows, path, tmp_path)
    summary = json.loads((tmp_path / "capability_correlations.json").read_text())
    assert len(summary["correlations"]) == 2
    assert {row["comparison"][3] for row in summary["correlations"]} == {"ur", "r"}
    assert all(
        row["n"] == 3 and row["spearman"] == 1.0 for row in summary["correlations"]
    )
    assert len([p for p in files if p.suffix == ".pdf"]) == 2


def test_diagnostic_catalog_references_the_same_method_settings(monkeypatch):
    from llm_api_provenance.framework.config import load_config_mapping

    monkeypatch.syspath_prepend(str(ROOT / "workflows"))
    from common import load_proxy

    from llm_api_provenance.framework.options import layer_for

    path = ROOT / "configs/proxies.yaml"
    catalog = yaml.safe_load(path.read_text())
    assert "defaults" not in catalog
    for row in catalog["models"]:
        # One preset per proxy: every task reads the same layer.
        assert not {"model", "layer", "batch_size", "relationship_config"} & row.keys()
        options = load_config_mapping(path.parent / row["config"])["method_options"]
        proxy = load_proxy(path, row["tag"], "r")
        assert proxy["model"] == options["model_name_or_path"]
        assert proxy["layer"] == layer_for(options["layer"], "r")
        for field in (
            "max_length",
            "batch_size",
            "dtype",
            "attention",
            "early_exit",
        ):
            assert proxy[field] == options[field]
        assert proxy["input_form"] == "r"


def test_relationship_presets_read_the_agent_layer():
    from llm_api_provenance.framework.config import load_config
    from llm_api_provenance.framework.options import resolve_options

    for path in sorted((ROOT / "configs/paper/bench-a").glob("reader-*.yaml")):
        tag, form = path.stem.removeprefix("reader-").rsplit("-", 1)
        agent = ROOT / f"configs/paper/agent/reader-{tag}-{form}.yaml"
        layers = {
            resolve_options(load_config(config))[0]["layer"] for config in (path, agent)
        }
        assert len(layers) == 1, path.name


def test_presets_may_give_one_layer_per_input_form(tmp_path, monkeypatch):
    """The layer is selected for UR and R separately; a preset can hold both."""
    from dataclasses import replace

    from llm_api_provenance.framework.config import load_config
    from llm_api_provenance.framework.options import layer_for, resolve_options

    assert layer_for(7, "r") == 7
    assert layer_for({"ur": 19, "r": 21}, "ur") == 19
    with pytest.raises(ValueError, match="layer"):
        layer_for({"ur": 19}, "r")

    (tmp_path / "method.yaml").write_text(
        "method: reader\nname: toy\nmethod_options:\n"
        "  model_name_or_path: stub\n  layer:\n    ur: 3\n    r: 5\n"
    )
    run = tmp_path / "run.yaml"
    run.write_text(
        f"extends:\n- {ROOT / 'configs/datasets/agent.yaml'}\n"
        f"- {ROOT / 'configs/tasks/closed-set.yaml'}\n- method.yaml\ninput_form: ur\n"
    )
    config = load_config(run)
    assert resolve_options(config)[0]["layer"] == 3
    # The input-ablation workflow switches the form of a loaded preset.
    assert resolve_options(replace(config, input_form="r"))[0]["layer"] == 5

    (tmp_path / "proxies.yaml").write_text(
        "models:\n- tag: toy\n  config: method.yaml\n"
    )
    monkeypatch.syspath_prepend(str(ROOT / "workflows"))
    from common import load_proxy

    assert load_proxy(tmp_path / "proxies.yaml", "toy", "ur")["layer"] == 3
    assert load_proxy(tmp_path / "proxies.yaml", "toy", "r")["layer"] == 5


@pytest.mark.parametrize(("form", "layer"), [("ur", 3), ("r", 5)])
def test_report_states_the_layer_that_was_read(tmp_path, monkeypatch, form, layer):
    """A preset with one layer per input form leaves the report unambiguous."""
    from llm_api_provenance.methods import reader

    batch = panel(form)
    records = [
        {"sample_id": i, "label": label, "prompt": "query", "response": "answer"}
        for i, label in zip(batch.sample_ids, batch.labels, strict=True)
    ]
    (tmp_path / "responses.jsonl").write_text("\n".join(map(json.dumps, records)))

    class Reader:
        def __init__(self, settings):
            self.layer = settings.layer

        def extract(self, records):
            return replace(batch, metadata={**batch.metadata, "layer": self.layer})

        def close(self):
            pass

    monkeypatch.setattr(reader, "ProxyReader", Reader)
    value = config(tmp_path, form)
    value = replace(
        value, method_options={**value.method_options, "layer": {"ur": 3, "r": 5}}
    )
    execute(value, builtin_registry())
    report = json.loads((value.output_dir / "report.json").read_text())
    assert report["layer"] == layer
    assert report["experiment"]["method_options"]["layer"] == {"ur": 3, "r": 5}
