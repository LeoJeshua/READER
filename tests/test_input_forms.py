from __future__ import annotations

import argparse
import json

import numpy as np
import pytest
import torch

from llm_api_provenance.data.records import ResponseRecord
from llm_api_provenance.features.io import FeatureBatch, load_features, save_features
from llm_api_provenance.inputs import add_input_form_argument, metadata_input_form
from llm_api_provenance.methods.dna_dynamic import (
    SentenceEmbeddingReader,
    SentenceEncoderConfig,
)
from llm_api_provenance.methods.llmmap import (
    EmbeddingPanel,
    LLMmapClosedClassifier,
    PromptResponseEmbeddingDataset,
)
from llm_api_provenance.methods.reader import ProxyConfig
from llm_api_provenance.paths import form_directory, form_file
from llm_api_provenance.tasks.closed_set import evaluate
from llm_api_provenance.training.probe import LinearSourceProbe


@pytest.mark.parametrize(
    "form", ["ur", "r"]
)
def test_requested_form_is_used(form):
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    assert parser.parse_args(["--input-form", form]).input_form == form
    config = ProxyConfig("test", 1, input_form=form)
    assert config.input_form == form
    with pytest.raises(SystemExit):
        parser.parse_args(["--view", form])
    with pytest.raises(ValueError, match="unknown input form"):
        ProxyConfig("test", 1, input_form="response_only")


def test_cli_form_defaults_to_ur_and_output_paths_are_disjoint(tmp_path):
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    assert parser.parse_args([]).input_form == "ur"
    assert form_file(tmp_path / "features.npz", "ur") != form_file(
        tmp_path / "features.npz", "r"
    )
    assert form_file(tmp_path / "ur/features.npz", "ur") == tmp_path / "ur/features.npz"
    with pytest.raises(ValueError, match="conflicts"):
        form_directory(tmp_path / "ur", "r")


@pytest.mark.parametrize("form", ["ur", "r"])
def test_encoder_consumes_requested_text_and_records_form(form):
    class Encoder:
        def encode(self, texts, **kwargs):
            self.texts = texts
            return np.ones((len(texts), 3), dtype=np.float32)

    reader = object.__new__(SentenceEmbeddingReader)
    reader.config = SentenceEncoderConfig("test", input_form=form)
    reader.encoder = Encoder()
    records = [ResponseRecord("id", "USER_QUERY", "MODEL_RESPONSE", "a", "a")]
    batch = reader.extract(records)
    assert ("USER_QUERY" in reader.encoder.texts[0]) == (form == "ur")
    assert "MODEL_RESPONSE" in reader.encoder.texts[0]
    assert batch.metadata["input_form"] == form


@pytest.mark.parametrize("form", ["ur", "r"])
def test_llmmap_r_never_reads_query_embeddings(tmp_path, form):
    metadata = {
        "complete": True,
        "benchmark": "agent",
        "variant": "2-way",
        "classes": ["a", "b"],
        "prompt_ids": ["p0", "p1"],
        "embedding_dim": 4,
        "max_length": 128,
        "embedding_model": "test",
        "input_form": form,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    np.save(tmp_path / "response_embeddings.npy", np.arange(16).reshape(2, 2, 4))
    if form == "ur":
        np.save(tmp_path / "query_embeddings.npy", np.ones((2, 4)) * 99)
    panel = EmbeddingPanel(tmp_path)
    trace, label = PromptResponseEmbeddingDataset(panel, np.array([1]))[1]
    assert label == 1
    width = 8 if form == "ur" else 4
    assert trace.shape == (1, width)
    np.testing.assert_array_equal(trace.numpy()[0, -4:], [12, 13, 14, 15])
    model = LLMmapClosedClassifier(
        embedding_dim=4,
        num_classes=2,
        feature_size=8,
        num_blocks=1,
        num_heads=2,
        input_form=form,
    ).eval()
    with torch.inference_mode():
        assert model(trace[None]).shape == (1, 2)


def test_artifact_form_mismatch_fails_before_evaluation(tmp_path):
    batch = FeatureBatch(
        np.ones((4, 2, 3), dtype=np.float32),
        ["a"] * 4,
        ["0", "1", "2", "3"],
        {"input_form": "r"},
    )
    path = tmp_path / "features.npz"
    save_features(path, batch)
    assert load_features(path).metadata["input_form"] == "r"
    with pytest.raises(ValueError, match="does not match"):
        evaluate(
            path,
            tmp_path / "report.json",
            tmp_path / "artifacts",
            budgets=(1,),
            grouping_seeds=(42,),
            n_splits=2,
            split_seed=42,
            device="cpu",
            input_form="ur",
        )
    assert not (tmp_path / "artifacts").exists()


def test_probe_roundtrip_keeps_form(tmp_path):
    probe = LinearSourceProbe(
        np.zeros((2, 3)),
        np.zeros(2),
        np.zeros(3),
        np.ones(3),
        ["a", "b"],
        input_form="r",
    )
    probe.save(tmp_path / "probe.npz", held_out_prompts=["q"])
    restored, held = LinearSourceProbe.load(tmp_path / "probe.npz")
    assert restored.input_form == "r" and held == ["q"]


def test_metadata_requires_explicit_current_form():
    assert metadata_input_form({"config": {"view": "response_only"}}) is None
    with pytest.raises(ValueError, match="unknown input form"):
        metadata_input_form({"input_form": "response_only"})
