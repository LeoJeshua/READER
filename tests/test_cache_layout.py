"""Keep derived computation caches separate from durable experiment artifacts."""

import json
import runpy
import sys
from pathlib import Path

import pytest

from llm_api_provenance.framework.config import ExperimentConfig
from llm_api_provenance.framework.runners import execute
from llm_api_provenance.methods.registry import builtin_registry


def _config(tmp_path, form):
    return ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "name": "model",
            "method": "llmmap",
            "input_form": form,
            "task": {"type": "closed_set_multiclass", "mode": "dynamic"},
            "dataset": {
                "name": "custom",
                "responses": [str(tmp_path / "records.jsonl")],
            },
            "output_root": str(tmp_path / "outputs"),
            "cache_root": str(tmp_path / "cache"),
        }
    )


@pytest.mark.parametrize("form", ["ur", "r"])
def test_llmmap_runner_keeps_embeddings_outside_output_tree(
    tmp_path, monkeypatch, form
):
    from llm_api_provenance.methods import llmmap_cli

    (tmp_path / "records.jsonl").write_text(
        json.dumps(
            {"sample_id": "q", "prompt": "query", "response": "answer", "label": "a"}
        )
        + "\n"
    )
    config = _config(tmp_path, form)
    seen = {}

    def cache(**kwargs):
        seen["cache"] = kwargs["output_dir"]
        assert kwargs["input_form"] == form
        kwargs["output_dir"].mkdir(parents=True)
        (kwargs["output_dir"] / "intermediate.bin").write_bytes(b"cache")

    def train(**kwargs):
        assert kwargs["cache_dir"] == seen["cache"]
        assert kwargs["output_dir"] == config.output_dir
        return {"complete": True, "cache": str(kwargs["cache_dir"])}

    monkeypatch.setattr(llmmap_cli, "cache_embeddings", cache)
    monkeypatch.setattr(llmmap_cli, "train_and_evaluate", train)
    execute(config, builtin_registry())
    assert seen["cache"] == config.cache_dir / "embeddings"
    assert config.cache_dir.name == config.output_dir.name == form
    assert (config.output_dir / "report.json").is_file()
    assert not list(config.output_root.rglob("intermediate.bin"))
    assert len(list(config.cache_root.rglob("intermediate.bin"))) == 1


def test_default_cache_root_and_incomplete_manifest_rejection(tmp_path):
    from dataclasses import asdict

    from llm_api_provenance.methods.registry import Capability, MethodSpec

    config = _config(tmp_path, "r")
    value = asdict(config)
    assert ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "name": "x",
            "method": "reader",
            "input_form": "ur",
            "task": value["task"],
            "dataset": {"name": "agent", "variant": "100-way"},
        }
    ).cache_root == Path("private/cache")
    # Persisted runs must contain the complete resolved configuration.
    from dataclasses import replace

    config = replace(config, method="minimal", cache_root=Path("private/cache"))
    registry = builtin_registry()
    registry.register(
        MethodSpec(
            "minimal",
            (Capability("closed_set_multiclass", "dynamic"),),
            lambda config: {"complete": True},
        )
    )
    config.output_dir.mkdir(parents=True)
    old = json.loads(json.dumps(asdict(config), default=str))
    old.pop("cache_root")
    (config.output_dir / "experiment.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="configuration changed"):
        execute(config, registry)


def test_layer_workflow_resolves_cache_and_report_roots_separately(
    tmp_path, monkeypatch
):
    from llm_api_provenance.experiments import layers

    calls = []
    monkeypatch.setattr(
        layers, "evaluate_layer_scan", lambda *args, **kwargs: calls.append(args)
    )
    config = tmp_path / "proxy.yaml"
    config.write_text("models:\n  - tag: test\n    config: method.yaml\n")
    (tmp_path / "method.yaml").write_text(
        "method_options:\n  model_name_or_path: stub\n  layer: 1\n"
    )
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "workflows"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "layer_scan",
            "--stage",
            "evaluate",
            "--proxy-tag",
            "test",
            "--proxy-config",
            str(config),
            "--input-form",
            "r",
            "--cache-root",
            str(tmp_path / "cache"),
            "--output-root",
            str(tmp_path / "outputs"),
        ],
    )
    runpy.run_path(str(root / "workflows/layer_scan.py"), run_name="__main__")
    assert calls == [
        (
            tmp_path / "cache/100-way/test/r",
            tmp_path / "outputs/100-way/test/r/report.json",
        )
    ]
