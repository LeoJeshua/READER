"""`provenance math`: Math scored by the models of a finished run."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from llm_api_provenance.features.io import FeatureBatch
from llm_api_provenance.framework.cli import main
from llm_api_provenance.reporting.runs import collect_rows

SOURCES = ["k-a", "k-b", "k-c"]
CENTERS = {"k-a": [6.0, 0.0], "k-b": [0.0, 6.0], "k-c": [-6.0, -6.0]}
PROMPTS = [f"p{index:02d}" for index in range(20)]  # four prompts per fold
MATH = [f"m{index:02d}" for index in range(8)]
ROOT = Path(__file__).resolve().parents[1]


def _stand_in(form: str, *, pair: bool, extracted: list[int]):
    """A reader whose fingerprints separate the sources on any panel."""

    class Reader:
        def __init__(self, settings):
            pass

        def extract(self, records):
            extracted.append(len(records))
            rng = np.random.default_rng(len(records))
            values = np.asarray([CENTERS[r.label] for r in records], dtype=np.float32)
            values += rng.normal(0, 0.1, values.shape).astype(np.float32)
            return FeatureBatch(
                features=np.stack([values, values], axis=1) if pair else values,
                labels=[r.label for r in records],
                sample_ids=[r.sample_id for r in records],
                metadata={"input_form": form},
            )

        def close(self):
            pass

    return Reader


def _config(tmp_path, method: str, form: str, options: dict, evaluation: dict):
    path = tmp_path / "run.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "stand-in",
                "method": method,
                "input_form": form,
                "task": {"type": "closed_set_multiclass", "mode": "dynamic"},
                "dataset": {
                    "name": "agent",
                    "root": str(tmp_path / "data"),
                    "variant": "100-way",
                },
                "method_options": options,
                "evaluation": {
                    "budgets": [1, 4],
                    "grouping_seeds": [42],
                    **evaluation,
                },
                "output_root": str(tmp_path / "outputs"),
                "cache_root": str(tmp_path / "cache"),
                "device": "cpu",
            }
        )
    )
    run = tmp_path / "outputs/agent/100-way/closed_set_multiclass/dynamic"
    return str(path), run / method / "stand-in" / form


@pytest.mark.parametrize(("method", "form"), [("reader", "ur"), ("dna_dynamic", "r")])
def test_math_reuses_enrollment_probes_and_fingerprints(
    tmp_path, monkeypatch, toy_bench, method, form
):
    from llm_api_provenance.methods import dna_dynamic, reader

    toy_bench(sources=SOURCES, enrolled=SOURCES, prompts=PROMPTS, math_prompts=MATH)
    extracted: list[int] = []
    if method == "reader":
        stand_in = _stand_in(form, pair=True, extracted=extracted)
        monkeypatch.setattr(reader, "ProxyReader", stand_in)
        options = {"model_name_or_path": "stand-in", "layer": 1}
    else:
        stand_in = _stand_in(form, pair=False, extracted=extracted)
        monkeypatch.setattr(dna_dynamic, "SentenceEmbeddingReader", stand_in)
        options = {"model_name_or_path": "stand-in"}
    config, run = _config(tmp_path, method, form, options, {})

    with pytest.raises(FileNotFoundError, match="provenance run"):
        main(["math", "--config", config])
    main(["run", "--config", config])
    main(["math", "--config", config])
    main(["math", "--config", config])
    # Each panel is fingerprinted once; the second call only scores.
    assert extracted == [len(SOURCES) * len(PROMPTS), len(SOURCES) * len(MATH)]
    report = json.loads((run / "math/report.json").read_text())
    assert report["benchmark"] == "math" and report["retrained"] is False
    assert report["split"] == "train_test" and report["enrollment_models"] == 1
    assert report["n_responses"] == len(SOURCES) * len(MATH)
    assert report["metrics_across_grouping_seeds"]["4"]["accuracy_mean"] == 1.0

    # The five fold probes of the paper protocol score the same fingerprints.
    cross = ["--config", config, "--split", "cross_validation"]
    main(["run", *cross, "--stage", "evaluate"])
    main(["math", *cross])
    assert len(extracted) == 2
    report = json.loads((run / "cross_validation/math/report.json").read_text())
    assert report["enrollment_models"] == 5
    assert report["paper_reporting"] == "metrics_across_folds"
    assert report["metrics_across_folds"]["1"]["accuracy_mean"] == 1.0

    rows = collect_rows(tmp_path / "outputs", "train_test")
    assert {row["dataset"] for row in rows} == {"agent", "math"}
    assert {row["split"] for row in rows} == {"train_test"}


@pytest.mark.parametrize(
    ("method", "form", "options", "evaluation"),
    [
        (
            "deberta",
            "r",
            {
                "train_batch_size": 8,
                "eval_batch_size": 16,
                "max_length": 16,
                "epochs": 1,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "warmup_ratio": 0.0,
            },
            {},
        ),
        (
            "llmmap",
            "ur",
            {"batch_size": 8, "max_length": 16, "local_files_only": True},
            {"epochs": 1, "batch_size": 8},
        ),
    ],
)
def test_math_scores_with_saved_checkpoints(
    tmp_path, toy_bench, tiny_classifier, method, form, options, evaluation
):
    toy_bench(sources=SOURCES, enrolled=SOURCES, prompts=PROMPTS, math_prompts=MATH)
    options = {"model_name_or_path": str(tiny_classifier), **options}
    config, run = _config(tmp_path, method, form, options, evaluation)

    main(["run", "--config", config])
    saved = sorted(p.name for p in (run / "checkpoints").iterdir())
    main(["math", "--config", config])
    # Scoring loads the enrollment checkpoint and writes no new one.
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == saved
    report = json.loads((run / "math/report.json").read_text())
    assert report["benchmark"] == "math" and report["retrained"] is False
    assert report["n_sources"] == len(SOURCES) and report["n_prompts"] == len(MATH)
    assert report["reporting"] == "metrics_across_grouping_seeds"
    assert set(report["metrics_across_grouping_seeds"]) == {"1", "4"}
    rows = collect_rows(tmp_path / "outputs")
    assert {row["dataset"] for row in rows} == {"agent", "math"}


def test_stress_workflow_shares_the_math_fingerprints(tmp_path, monkeypatch, toy_bench):
    """The workflow's Math condition and `provenance math` extract only once."""
    from llm_api_provenance.methods import reader

    # The workflow reports every budget up to 100 responses per source.
    panel = [f"m{index:03d}" for index in range(100)]
    toy_bench(sources=SOURCES, enrolled=SOURCES, prompts=PROMPTS, math_prompts=panel)
    extracted: list[int] = []
    monkeypatch.setattr(
        reader, "ProxyReader", _stand_in("ur", pair=True, extracted=extracted)
    )
    options = {"model_name_or_path": "stand-in", "layer": 1}
    config, run = _config(tmp_path, "reader", "ur", options, {})
    main(["run", "--config", config])

    (tmp_path / "proxies.yaml").write_text(
        "models:\n  - tag: stand-in\n    config: preset.yaml\n"
    )
    preset = {
        **options,
        "max_length": 64,
        "batch_size": 4,
        "dtype": "float32",
        "attention": "auto",
        "early_exit": False,
    }
    (tmp_path / "preset.yaml").write_text(yaml.safe_dump({"method_options": preset}))
    monkeypatch.syspath_prepend(str(ROOT / "workflows"))
    arguments = {
        "--input-form": "ur",
        "--proxy-tag": "stand-in",
        "--condition": "math",
        "--data-root": tmp_path / "data",
        "--proxy-config": tmp_path / "proxies.yaml",
        "--enrollment-root": tmp_path / "outputs",
        "--output-root": tmp_path / "stress",
        "--device": "cpu",
    }
    argv = [str(part) for item in arguments.items() for part in item]
    monkeypatch.setattr(sys, "argv", ["stress_tests", *argv])
    runpy.run_path(str(ROOT / "workflows/stress_tests.py"), run_name="__main__")
    assert (run / "math-features.npz").is_file()
    main(["math", "--config", config])
    # The workflow fingerprinted the Math panel; the command reused the file.
    assert extracted == [len(SOURCES) * len(PROMPTS), len(SOURCES) * len(panel)]
    workflow = json.loads(
        (tmp_path / "stress/100-way/stand-in/ur/math/report.json").read_text()
    )
    command = json.loads((run / "math/report.json").read_text())
    assert (
        workflow["metrics_by_grouping_seed"]["42"]["1"]
        == command["metrics_by_grouping_seed"]["42"]["1"]
    )


def test_math_needs_an_agent_closed_set_run(tmp_path):
    from llm_api_provenance.framework.config import ExperimentConfig
    from llm_api_provenance.framework.runners import execute_math

    config = ExperimentConfig.from_dict(
        {
            "schema_version": 1,
            "name": "pairs",
            "method": "mpt",
            "input_form": "r",
            "task": {"type": "relationship_binary", "mode": "static"},
            "dataset": {"name": "bench-a-derived", "root": str(tmp_path)},
        }
    )
    with pytest.raises(ValueError, match="Agent"):
        execute_math(config)
