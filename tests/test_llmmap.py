import json

import numpy as np
import torch

from llm_api_provenance.methods.llmmap import (
    EmbeddingPanel,
    LLMmapClosedClassifier,
    PromptResponseEmbeddingDataset,
)


def _panel(tmp_path) -> EmbeddingPanel:
    root = tmp_path / "panel"
    root.mkdir()
    manifest = {
        "schema_version": 1,
        "protocol": "llmmap_e5_panel_v1",
        "benchmark": "agent",
        "variant": "2-way",
        "classes": ["source-a", "source-b"],
        "prompt_ids": ["p0", "p1", "p2"],
        "embedding_dim": 4,
        "max_length": 512,
        "max_response_chars": 650,
        "max_response_tokens": None,
        "embedding_model": "synthetic-e5",
        "complete": True,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    np.save(root / "query_embeddings.npy", np.arange(12).reshape(3, 4))
    np.save(root / "response_embeddings.npy", np.arange(24).reshape(2, 3, 4))
    return EmbeddingPanel(root)


def test_llmmap_panel_dataset_preserves_source_prompt_order(tmp_path) -> None:
    panel = _panel(tmp_path)
    dataset = PromptResponseEmbeddingDataset(panel, np.asarray([2, 0]))
    trace, label = dataset[2]
    assert label == 1
    assert trace.shape == (1, 8)
    np.testing.assert_array_equal(trace.numpy()[0, :4], [8, 9, 10, 11])
    np.testing.assert_array_equal(trace.numpy()[0, 4:], [20, 21, 22, 23])


def test_llmmap_closed_classifier_shape() -> None:
    model = LLMmapClosedClassifier(
        embedding_dim=8,
        num_classes=5,
        feature_size=16,
        num_blocks=3,
        num_heads=4,
    ).eval()
    with torch.inference_mode():
        logits = model(torch.randn(3, 1, 16))
    assert logits.shape == (3, 5)


def _separable_panel(tmp_path, name: str, *, prompts: int = 10) -> EmbeddingPanel:
    root = tmp_path / name
    root.mkdir()
    manifest = {
        "schema_version": 1,
        "protocol": "llmmap_e5_panel_v1",
        "benchmark": "agent",
        "variant": "2-way",
        "classes": ["source-a", "source-b"],
        "prompt_ids": [f"p{index}" for index in range(prompts)],
        "embedding_dim": 8,
        "max_length": 512,
        "max_response_chars": 650,
        "max_response_tokens": None,
        "embedding_model": "synthetic-e5",
        "complete": True,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rng = np.random.default_rng(0)
    responses = rng.normal(0, 0.05, size=(2, prompts, 8)).astype(np.float32)
    responses[0, :, 0] += 3.0
    responses[1, :, 1] += 3.0
    np.save(root / "query_embeddings.npy", np.zeros((prompts, 8), dtype=np.float32))
    np.save(root / "response_embeddings.npy", responses)
    return EmbeddingPanel(root)


def test_llmmap_train_test_equals_first_cross_validation_fold(tmp_path) -> None:
    from llm_api_provenance.methods.llmmap_cli import (
        evaluate_external,
        train_and_evaluate,
    )

    panel = _separable_panel(tmp_path, "enrollment")
    settings = {
        "cache_dir": panel.root,
        "device": "cpu",
        "epochs": 1,
        "learning_rate": 1e-3,
        "batch_size": 4,
        "num_workers": 0,
        "n_splits": 5,
        "split_seed": 42,
        "train_seed": 4242,
        "budgets": (1, 2),
        "grouping_seeds": (42,),
    }
    default = train_and_evaluate(output_dir=tmp_path / "default", **settings)
    cross = train_and_evaluate(
        output_dir=tmp_path / "cross", split="cross_validation", **settings
    )
    assert default["split"] == "train_test" and len(default["folds"]) == 1
    assert default["n_scored_responses"] == 4 and cross["n_scored_responses"] == 20
    assert default["metrics_by_fold"]["0"] == cross["metrics_by_fold"]["0"]

    external = _separable_panel(tmp_path, "external")
    for protocol in ("prompt_matched_out_of_fold", "fold_model_ensemble"):
        report = evaluate_external(
            cache_dir=external.root,
            checkpoints_dir=tmp_path / "default" / "checkpoints",
            output=tmp_path / f"{protocol}.json",
            protocol=protocol,
            device="cpu",
            batch_size=4,
            num_workers=0,
            split_seed=42,
            budgets=(1, 2),
            grouping_seeds=(42,),
        )
        assert report["complete"] and report["retrained"] is False
        assert "1" in report["metrics_across_grouping_seeds"]
