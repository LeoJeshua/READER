"""Stand-ins shared by the command-level tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def tiny_classifier(tmp_path) -> Path:
    """A one-layer encoder that the model-loading code can load by path."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    words = ["alpha", "beta", "gamma", "delta", "query", "answer", "other"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    directory = tmp_path / "tiny-encoder"
    directory.mkdir()
    (directory / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(directory / "vocab.txt")).save_pretrained(
        directory
    )
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
        )
    ).save_pretrained(directory)
    return directory


def _write(path: Path, rows: list[dict]) -> dict:
    """Write one Parquet table and return its manifest entry."""
    from llm_api_provenance.data.release import rows_sha256

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return {
        "records": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows_sha256": rows_sha256(rows),
    }


@pytest.fixture
def toy_bench(tmp_path):
    """Build a READER-Bench mirror under ``tmp_path/data``; returns the data root.

    Every source answers every prompt with its own label. The Agent prompts
    are split like the release: the first prompt-grouped fold is ``test``.
    """
    from llm_api_provenance.evaluation.protocol import prompt_grouped_folds

    def build(
        *,
        sources: list[str],
        enrolled: list[str],
        prompts: list[str],
        math_prompts: list[str] | None = None,
        open_set: dict | None = None,
    ) -> Path:
        _train, test = next(prompt_grouped_folds(prompts))
        held_out = {prompts[index] for index in test}

        def rows(ids: list[str]) -> list[dict]:
            return [
                {
                    "sample_id": prompt,
                    "label": label,
                    "model_name": label,
                    "probe_category": "c",
                    "prompt": "query",
                    "response": label,
                }
                for label in sources
                for prompt in ids
            ]

        bench = tmp_path / "data/READER-Bench"
        bench.mkdir(parents=True)
        models = _write(
            bench / "models.parquet", [{"label": label} for label in sources]
        )
        configs = {
            "agent": {
                split: _write(
                    bench / f"agent/{split}.parquet",
                    rows([p for p in prompts if (p in held_out) == (split == "test")]),
                )
                for split in ("train", "test")
            }
        }
        if math_prompts:
            configs["math"] = {
                "test": _write(bench / "math/test.parquet", rows(math_prompts))
            }
        manifest = {
            "name": "READER-Bench",
            "schema_version": 2,
            "sources": len(sources),
            "variants": {"100-way": enrolled},
            "split": {"test_sample_ids": sorted(held_out)},
            "configs": configs,
            "models": {"path": "models.parquet", **models},
        }
        if open_set:
            manifest["open_set"] = {"known_variant": "100-way", **open_set}
        (bench / "manifest.json").write_text(json.dumps(manifest))
        return tmp_path / "data"

    return build
