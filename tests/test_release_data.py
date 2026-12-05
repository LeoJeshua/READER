"""The benchmark mirrored from the Hub and the deployment-shift metrics."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llm_api_provenance.data.records import iter_records, read_rows
from llm_api_provenance.data.release import DatasetRelease, HubDataset, rows_sha256
from llm_api_provenance.evaluation.shift import (
    TRAINING_REGIMES,
    accuracy_at_1,
    accuracy_at_100,
    conversation_prefix_accuracy,
)


def _write(path: Path, rows: list[dict]) -> dict:
    """Write one Parquet table and return its manifest entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return {
        "records": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows_sha256": rows_sha256(rows),
    }


def _mirror(root: Path, name: str = "READER-Bench") -> Path:
    """A two-source READER-Bench mirror with three prompts, one held out.

    READER-Bench-Shift is built alike: one of the two sources, with responses
    of its own to the same prompts.
    """
    bench = root / name
    shifted = name != "READER-Bench"
    # The roster order of READER-Bench differs from the alphabetical order.
    labels = ["a-model"] if shifted else ["b-model", "a-model"]
    prefix = "shift:" if shifted else ""

    def rows(prompts):
        return [
            {"sample_id": p, "label": label, "model_name": f"org/{label}",
             "probe_category": "c", "prompt": f"q{p}",
             "response": f"{prefix}{label}:{p}"}
            for label in labels
            for p in prompts
        ]

    configs = {
        "agent": {
            "train": _write(bench / "agent/train.parquet", rows(["p0", "p2"])),
            "test": _write(bench / "agent/test.parquet", rows(["p1"])),
        },
        "math": {"test": _write(bench / "math/test.parquet", rows(["m0"]))},
    }
    models = _write(
        bench / "models.parquet",
        [
            {"label": label, "model_name": f"org/{label}", "enrolled": True}
            for label in labels
        ],
    )
    manifest = {
        "name": name,
        "schema_version": 2,
        "sources": len(labels),
        "variants": (
            {"30-way": labels}
            if shifted
            else {"1-way": ["b-model"], "2-way": labels}
        ),
        "split": {"test_sample_ids": ["p1"]},
        "configs": configs,
        "models": {"path": "models.parquet", **models},
    }
    (bench / "manifest.json").write_text(json.dumps(manifest))
    return bench


def test_records_follow_roster_then_prompt_order(tmp_path):
    _mirror(tmp_path)
    release = DatasetRelease(tmp_path)
    assert release.variants == ("1-way", "2-way", "30-way")
    assert release.labels("1-way") == ["b-model"]
    panel = release.records("2-way", "agent")
    assert [(r.label, r.sample_id) for r in panel] == [
        ("b-model", "p0"), ("b-model", "p1"), ("b-model", "p2"),
        ("a-model", "p0"), ("a-model", "p1"), ("a-model", "p2"),
    ]
    assert [r.sample_id for r in release.records("1-way", "agent", "test")] == ["p1"]
    assert len(release.records("2-way", "math")) == 2
    assert release.bench.validate(full=True) == {
        "sources": 2, "files": 4, "records": 8, "full_validation": True
    }
    with pytest.raises(ValueError, match="unknown variant"):
        release.labels("3-way")


def test_shift_sources_are_read_from_their_own_dataset(tmp_path):
    _mirror(tmp_path)
    _mirror(tmp_path, "READER-Bench-Shift")
    release = DatasetRelease(tmp_path)
    assert release.labels("30-way") == ["a-model"]
    assert [row["label"] for row in release.roster("30-way")] == ["a-model"]
    assert [(r.sample_id, r.response) for r in release.records("30-way", "agent")] == [
        ("p0", "shift:a-model:p0"), ("p1", "shift:a-model:p1"),
        ("p2", "shift:a-model:p2"),
    ]
    assert [r.response for r in release.records("30-way", "math")] == [
        "shift:a-model:m0"
    ]
    # The same source has other responses in READER-Bench.
    assert [r.response for r in release.records("2-way", "agent", "test")] == [
        "b-model:p1", "a-model:p1"
    ]


def test_validation_detects_modified_files(tmp_path):
    bench = _mirror(tmp_path)
    _write(bench / "math/test.parquet", [{"sample_id": "changed"}])
    with pytest.raises(ValueError, match="checksum mismatch"):
        HubDataset(tmp_path, "READER-Bench", download=False).validate()
    with pytest.raises(FileNotFoundError, match="provenance data download"):
        HubDataset(tmp_path / "empty", "READER-Bench", download=False)
    manifest = json.loads((bench / "manifest.json").read_text())
    manifest["variants"]["2-way"] = ["a-model", "b-model"]  # not in roster order
    manifest["configs"]["math"]["test"] = _write(bench / "math/test.parquet", [])
    (bench / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="ordered subset"):
        HubDataset(tmp_path, "READER-Bench", download=False).validate()


def test_full_validation_decodes_every_row(tmp_path):
    bench = _mirror(tmp_path)
    manifest = json.loads((bench / "manifest.json").read_text())
    entry = manifest["configs"]["math"]["test"]
    for key, value, message in (
        ("rows_sha256", "0" * 64, "row checksum mismatch"),
        ("records", 3, "record count mismatch"),
    ):
        changed = json.loads(json.dumps(manifest))
        changed["configs"]["math"]["test"] = {**entry, key: value}
        (bench / "manifest.json").write_text(json.dumps(changed))
        dataset = HubDataset(tmp_path, "READER-Bench", download=False)
        dataset.validate()  # the file itself is unchanged
        with pytest.raises(ValueError, match=message):
            dataset.validate(full=True)
    manifest["schema_version"] = 1  # the earlier JSONL layout
    (bench / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported READER-Bench manifest"):
        HubDataset(tmp_path, "READER-Bench", download=False)


def test_rows_are_read_alike_from_parquet_and_jsonl(tmp_path):
    rows = [
        {"sample_id": f"p{i}", "label": "a", "prompt": "q", "response": f"答案 {i}"}
        for i in range(3)
    ]
    lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (tmp_path / "rows.jsonl").write_text(lines, encoding="utf-8")
    (tmp_path / "rows.jsonl.gz").write_bytes(gzip.compress(lines.encode("utf-8")))
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "rows.parquet")
    for name in ("rows.jsonl", "rows.jsonl.gz", "rows.parquet"):
        assert read_rows(tmp_path / name) == rows
        records = list(iter_records(tmp_path / name))
        assert [r.response for r in records] == [row["response"] for row in rows]
    # The row digest is the digest of the JSON lines, whatever the file format.
    assert rows_sha256(rows) == hashlib.sha256(lines.encode("utf-8")).hexdigest()
    pq.write_table(
        pa.Table.from_pylist([{**rows[0], "response": " "}]), tmp_path / "bad.parquet"
    )
    with pytest.raises(ValueError, match="bad.parquet:1: invalid response record"):
        list(iter_records(tmp_path / "bad.parquet"))


def test_bench_a_tables(tmp_path):
    from llm_api_provenance.data.records import read_splits
    from llm_api_provenance.experiments.bench_a import response_method_features
    from llm_api_provenance.framework.config import DatasetConfig
    from llm_api_provenance.framework.datasets import load_responses, relationship_paths

    _mirror(tmp_path)
    _mirror(tmp_path, "READER-Bench-Shift")
    root = tmp_path / "Bench-A-derived"
    models = ["org/parent", "org/child", "org/other"]
    responses = [
        {"sample_id": f"bench-a-{i}", "label": model, "model_name": model,
         "prompt": f"q{i}", "response": "" if (model, i) == ("org/other", 1) else
         f"{model.split('/')[1][0]}{i}"}
        for model in models
        for i in (1, 0)  # not in prompt order inside a model
    ]
    pairs = [
        {"pair_id": "pair-0", "label": 1, "model_a": "org/parent",
         "model_b": "org/child"},
        {"pair_id": "pair-1", "label": 0, "model_a": "org/parent",
         "model_b": "org/other"},
    ]
    splits = [
        {"split_id": 0, "train_pair_ids": ["pair-0"], "test_pair_ids": ["pair-1"],
         "train_counts": {"related": 1, "unrelated": 0}},
        {"split_id": 1, "train_pair_ids": ["pair-1"], "test_pair_ids": ["pair-0"],
         "train_counts": {"related": 0, "unrelated": 1}},
    ]

    def table(name, rows):
        return {"path": f"{name}.parquet", **_write(root / f"{name}.parquet", rows)}

    manifest = {
        "name": "Bench-A-derived",
        "schema_version": 2,
        "models": len(models),
        "records": len(responses),
        "prompt_panel": table("prompts", [{"sample_id": "bench-a-0", "prompt": "q0"}]),
        "main_pairs": table("pairs/pair_disjoint", pairs),
        "disjoint_pairs": table("pairs/disjoint_union", pairs[:1]),
        "responses": table("responses", responses),
        "model_roster": table("models", [{"model": model} for model in models]),
        "splits": {
            "pair_disjoint": {
                **table("splits/pair_disjoint", splits),
                "summary": {"n_pairs": 2},
            }
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    release = DatasetRelease(tmp_path)
    assert release.validate(full=True) == {
        "READER-Bench": {
            "sources": 2, "files": 4, "records": 8, "full_validation": True
        },
        "READER-Bench-Shift": {
            "sources": 1, "files": 4, "records": 4, "full_validation": True
        },
        "Bench-A-derived": {
            "models": 3, "files": 6, "records": 6, "full_validation": True
        },
    }
    assert [row["model"] for row in release.bench_a_models()] == models
    config = DatasetConfig(name="bench-a-derived", root=tmp_path)
    loaded = load_responses(config, allow_empty=True)
    assert [(r.label, r.sample_id) for r in loaded] == [
        (row["label"], row["sample_id"]) for row in responses
    ]
    with pytest.raises(ValueError, match="invalid response record"):
        load_responses(config)  # one response is empty
    pairs_path, splits_path = relationship_paths(config, "pair_disjoint")
    assert pairs_path == root / "pairs/pair_disjoint.parquet"
    assert splits_path == root / "splits/pair_disjoint.parquet"
    # Split definitions read alike from the released table and from a JSON file.
    assert read_splits(splits_path) == {"splits": splits}
    (tmp_path / "custom.json").write_text(json.dumps({"splits": splits}))
    assert read_splits(tmp_path / "custom.json") == read_splits(splits_path)
    with pytest.raises(ValueError, match="unknown Bench-A split"):
        relationship_paths(config, "model_disjoint")
    features = response_method_features(release, read_rows(pairs_path))
    assert features["mpt"].shape == features["phylolm"].shape == (2, 1)
    (root / "splits/pair_disjoint.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        release.validate()


def test_shift_metrics():
    targets = np.repeat(np.arange(3), 100)
    prompts = np.tile(np.arange(100), 3)
    logp = np.full((300, 3), -5.0)
    logp[np.arange(300), targets] = -0.1
    logp[:60] = [-0.1, -0.2, -5.0]
    logp[:60, 1] = -0.05  # 60 responses of source 0 are individually misread
    assert accuracy_at_1(logp, targets)["accuracy"] == pytest.approx(0.8)
    # Accumulated over 100 prompts the source is still identified.
    assert accuracy_at_100(logp, targets, prompts)["accuracy"] == 1.0
    with pytest.raises(ValueError, match="100 distinct prompts"):
        accuracy_at_100(logp[:150], targets[:150], prompts[:150])

    turns = np.full((4, 5, 2), -2.0)
    turns[:, :, 0] = -0.3
    turns[0, 0] = [-2.0, -0.3]  # one wrong first turn, corrected by later turns
    result = conversation_prefix_accuracy(turns, np.zeros(4, dtype=int))
    assert result["1"] == {"current": 0.75, "within_conversation": 0.75}
    assert result["5"] == {"current": 1.0, "within_conversation": 1.0}
    assert all(
        100 * len(folds) + 100 * len(domains) == 400
        for folds, domains in TRAINING_REGIMES.values()
    )
