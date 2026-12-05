"""Dynamic LLMmap adaptation used in the Agent-prompt experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from llm_api_provenance.artifacts import atomic_json as _atomic_json
from llm_api_provenance.cost import (
    audit_summary,
    parameter_count,
    per_response,
    timed,
)
from llm_api_provenance.data.records import ResponseRecord
from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.evaluation.grouped import (
    frozen_model_metrics,
    grouped_oof_metrics_detailed,
    grouped_panel_metrics,
)
from llm_api_provenance.evaluation.protocol import (
    EVALUATION_SPLITS,
    evaluation_folds,
    held_out_rows,
    prompt_grouped_folds,
)
from llm_api_provenance.inputs import add_input_form_argument, normalize_input_form
from llm_api_provenance.methods.llmmap import (
    E5Embedder,
    EmbeddingPanel,
    LLMmapClosedClassifier,
    PromptResponseEmbeddingDataset,
    seed_everything,
)
from llm_api_provenance.paths import form_directory, form_file

DEFAULT_BUDGETS = (1, 5, 10, 20, 50, 100)
DEFAULT_GROUPING_SEEDS = (42, 43, 44)


def _load_aligned_panel(
    release: DatasetRelease,
    variant: str,
    benchmark: str,
) -> tuple[list[str], list[str], list[str], list[list[str]]]:
    classes = release.labels(variant)
    by_label: dict[str, list[ResponseRecord]] = {label: [] for label in classes}
    for record in release.records(variant, benchmark):
        by_label[record.label].append(record)
    reference_ids: list[str] | None = None
    reference_prompts: list[str] | None = None
    responses = []
    for label in classes:
        rows = by_label[label]
        sample_ids = [row.sample_id for row in rows]
        prompts = [row.prompt for row in rows]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"duplicate prompt IDs for {label}")
        if reference_ids is None:
            reference_ids = sample_ids
            reference_prompts = prompts
        elif sample_ids != reference_ids or prompts != reference_prompts:
            raise ValueError(f"response panel is not aligned at {label}")
        responses.append([row.response for row in rows])
    if reference_ids is None or reference_prompts is None:
        raise ValueError("empty response panel")
    return classes, reference_ids, reference_prompts, responses


def aligned_records(records: list[ResponseRecord]):
    """Normalize custom records to an aligned source-by-prompt panel."""
    panel = {}
    for record in records:
        rows = panel.setdefault(record.label, {})
        if record.sample_id in rows:
            raise ValueError("duplicate prompt ID within a model panel")
        rows[record.sample_id] = record
    if not panel:
        raise ValueError("empty response panel")
    classes = sorted(panel)
    prompt_ids = sorted(panel[classes[0]])
    prompts = [panel[classes[0]][key].prompt for key in prompt_ids]
    responses = []
    for label in classes:
        if sorted(panel[label]) != prompt_ids:
            raise ValueError("model panels have different prompt IDs")
        if [panel[label][key].prompt for key in prompt_ids] != prompts:
            raise ValueError("model panels have different queries for the same ID")
        responses.append([panel[label][key].response for key in prompt_ids])
    return classes, prompt_ids, prompts, responses


def cache_embeddings(
    *,
    data_root: Path,
    variant: str,
    benchmark: str,
    output_dir: Path,
    model_name_or_path: str,
    device: str,
    batch_size: int,
    max_length: int,
    max_response_chars: int | None,
    max_response_tokens: int | None,
    local_files_only: bool,
    input_form: str = "ur",
    records: list[ResponseRecord] | None = None,
) -> dict[str, Any]:
    input_form = normalize_input_form(input_form)
    manifest_path = output_dir / "manifest.json"
    if records is None:
        release = DatasetRelease(data_root)
        classes, prompt_ids, prompts, responses = _load_aligned_panel(
            release, variant, benchmark
        )
    else:
        classes, prompt_ids, prompts, responses = aligned_records(records)
    panel_digest = hashlib.sha256(
        json.dumps(
            [classes, prompt_ids, prompts, responses], ensure_ascii=False
        ).encode()
    ).hexdigest()
    cache_settings = {
        "input_form": input_form,
        "embedding_model": model_name_or_path,
        "max_length": max_length,
        "max_response_chars": max_response_chars,
        "max_response_tokens": max_response_tokens,
        "panel_sha256": panel_digest,
    }
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in cache_settings.items()):
            raise ValueError("cached LLMmap panel or extraction settings differ")
        EmbeddingPanel(output_dir)  # Validate completeness and array shapes.
        return manifest
    embedder = E5Embedder(
        model_name_or_path,
        device=device,
        max_length=max_length,
        local_files_only=local_files_only,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = {
        "schema_version": 1,
        "protocol": "llmmap_e5_panel_v1",
        "panel_sha256": panel_digest,
        "benchmark": benchmark,
        "variant": variant,
        "classes": classes,
        "prompt_ids": prompt_ids,
        "embedding_dim": embedder.embedding_dim,
        "max_length": max_length,
        "max_response_chars": max_response_chars,
        "max_response_tokens": max_response_tokens,
        "embedding_model": model_name_or_path,
        "input_form": input_form,
    }
    progress_path = output_dir / "progress.json"
    progress = {
        **expected,
        "query_complete": False,
        "completed_classes": 0,
        "embedding_seconds": 0.0,
    }
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if progress.get(key) != value:
                raise ValueError(f"cache configuration changed for {key}")

    if input_form == "ur":
        query_path = output_dir / "query_embeddings.npy"
        if query_path.is_file():
            query_array = np.lib.format.open_memmap(query_path, mode="r+")
        else:
            query_array = np.lib.format.open_memmap(
                query_path,
                mode="w+",
                dtype=np.float16,
                shape=(len(prompt_ids), embedder.embedding_dim),
            )
        if query_array.shape != (len(prompt_ids), embedder.embedding_dim):
            raise ValueError("existing query cache has the wrong shape")
        if not progress["query_complete"]:
            queries, seconds = timed(
                lambda: embedder.encode(prompts, batch_size=batch_size)
            )
            query_array[:] = queries.astype(np.float16)
            query_array.flush()
            progress["embedding_seconds"] += seconds
            progress["query_complete"] = True
            _atomic_json(progress_path, progress)

    response_path = output_dir / "response_embeddings.npy"
    expected_shape = (len(classes), len(prompt_ids), embedder.embedding_dim)
    if response_path.is_file():
        response_array = np.lib.format.open_memmap(response_path, mode="r+")
    else:
        response_array = np.lib.format.open_memmap(
            response_path,
            mode="w+",
            dtype=np.float16,
            shape=expected_shape,
        )
    if response_array.shape != expected_shape:
        raise ValueError("existing response cache has the wrong shape")
    for class_index in range(int(progress["completed_classes"]), len(classes)):
        texts = responses[class_index]
        if max_response_tokens is not None:
            texts = embedder.truncate_by_tokens(texts, max_response_tokens)
        elif max_response_chars is not None:
            texts = [text[:max_response_chars] for text in texts]
        embedded, seconds = timed(
            lambda texts=texts: embedder.encode(texts, batch_size=batch_size)
        )
        response_array[class_index] = embedded.astype(np.float16)
        response_array.flush()
        progress["embedding_seconds"] += seconds
        progress["completed_classes"] = class_index + 1
        _atomic_json(progress_path, progress)
        print(
            f"embedded {class_index + 1}/{len(classes)} {classes[class_index]}",
            flush=True,
        )
    n_responses = len(classes) * len(prompt_ids)
    manifest = {
        **expected,
        "cost": {
            "responses": n_responses,
            "seconds": progress["embedding_seconds"],
            "seconds_per_response": per_response(
                progress["embedding_seconds"], n_responses
            ),
            "batch_size": batch_size,
            "encoder_parameters": (
                parameter_count(embedder.model) if hasattr(embedder, "model") else None
            ),
            "device": device,
        },
        "complete": True,
    }
    _atomic_json(manifest_path, manifest)
    progress_path.unlink(missing_ok=True)
    return manifest


def _loader(
    panel: EmbeddingPanel,
    positions: np.ndarray,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        PromptResponseEmbeddingDataset(panel, positions),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def _new_model(panel: EmbeddingPanel, device: torch.device) -> LLMmapClosedClassifier:
    return LLMmapClosedClassifier(
        embedding_dim=panel.metadata.embedding_dim,
        num_classes=len(panel.metadata.classes),
        input_form=panel.metadata.input_form,
        feature_size=384,
        num_blocks=3,
        num_heads=4,
    ).to(device)


def _train_epoch(model, optimizer, loader, device: torch.device) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for traces, labels in loader:
        traces = traces.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(traces)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        size = labels.numel()
        total_loss += float(loss.detach()) * size
        total_correct += int((logits.argmax(1) == labels).sum())
        total += size
    return {
        "loss": total_loss / total,
        "accuracy": total_correct / total,
        "examples": total,
    }


def _fit(
    panel: EmbeddingPanel,
    positions: np.ndarray,
    *,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[LLMmapClosedClassifier, list[dict[str, Any]]]:
    """Train one classifier on every source of ``panel`` at the given prompts."""
    seed_everything(seed)
    model = _new_model(panel, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for epoch in range(1, epochs + 1):
        loader = _loader(
            panel,
            positions,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            seed=seed + epoch,
        )
        history.append(
            {"epoch": epoch, **_train_epoch(model, optimizer, loader, device)}
        )
    return model, history


@torch.inference_mode()
def _predict(model, loader, device: torch.device) -> np.ndarray:
    model.eval()
    values = []
    for traces, _labels in loader:
        logits = model(traces.to(device, non_blocking=True))
        values.append(torch.log_softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(values).astype(np.float32)


def _flat_indices(
    prompt_positions: np.ndarray,
    n_classes: int,
    n_prompts: int,
) -> np.ndarray:
    return np.concatenate(
        [class_index * n_prompts + prompt_positions for class_index in range(n_classes)]
    )


def train_and_evaluate(
    *,
    cache_dir: Path,
    output_dir: Path,
    device: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    n_splits: int,
    split_seed: int,
    train_seed: int,
    budgets: tuple[int, ...],
    grouping_seeds: tuple[int, ...],
    split: str = "train_test",
) -> dict[str, Any]:
    panel = EmbeddingPanel(cache_dir)
    n_classes = len(panel.metadata.classes)
    n_prompts = len(panel.metadata.prompt_ids)
    labels = [label for label in panel.metadata.classes for _ in range(n_prompts)]
    sample_ids = panel.metadata.prompt_ids * n_classes
    y = np.repeat(np.arange(n_classes, dtype=np.int64), n_prompts)
    oof_logp = np.full((len(labels), n_classes), np.nan, dtype=np.float32)
    fold_assignments = np.full(len(labels), -1, dtype=np.int16)
    fold_reports = []
    torch_device = torch.device(device)
    folds = evaluation_folds(panel.metadata.prompt_ids, n_splits, split_seed, split)
    for fold_index, (train_positions, test_positions) in enumerate(folds):
        fold_seed = train_seed + fold_index * 100003
        (model, history), fit_seconds = timed(
            lambda positions=train_positions, seed=fold_seed: _fit(
                panel,
                positions,
                device=torch_device,
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                num_workers=num_workers,
                seed=seed,
            )
        )
        test_loader = _loader(
            panel,
            test_positions,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            seed=fold_seed,
        )
        flat_test = _flat_indices(test_positions, n_classes, n_prompts)
        test_logp, score_seconds = timed(
            lambda model=model, loader=test_loader: _predict(
                model, loader, torch_device
            )
        )
        oof_logp[flat_test] = test_logp
        fold_assignments[flat_test] = fold_index
        trainable_parameters = parameter_count(model)
        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "protocol": "llmmap_q1_dynamic_v1",
                "fold": fold_index,
                "classes": panel.metadata.classes,
                "embedding_dim": panel.metadata.embedding_dim,
                "input_form": panel.metadata.input_form,
                "model_state_dict": model.state_dict(),
            },
            checkpoint_dir / f"fold-{fold_index}.pt",
        )
        fold_reports.append(
            {
                "fold": fold_index,
                "train_prompts": int(len(train_positions)),
                "test_prompts": int(len(test_positions)),
                "history": history,
                "fit_seconds": fit_seconds,
                "score_seconds": score_seconds,
            }
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scored = held_out_rows(fold_assignments, split)
    if np.isnan(oof_logp[scored]).any():
        raise AssertionError("incomplete LLMmap held-out predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "oof_log_posteriors.npz",
        log_posteriors=oof_logp[scored],
        labels=y[scored],
        classes=np.asarray(panel.metadata.classes, dtype=object),
        sample_ids=np.asarray(sample_ids, dtype=object)[scored],
        fold_assignments=fold_assignments[scored],
    )
    by_seed, summary, by_fold, fold_summary = grouped_oof_metrics_detailed(
        labels=[labels[index] for index in scored],
        classes=panel.metadata.classes,
        fold_assignments=fold_assignments[scored],
        log_posteriors=oof_logp[scored],
        budgets=budgets,
        grouping_seeds=grouping_seeds,
    )
    report = {
        "schema_version": 1,
        "protocol": "llmmap_q1_dynamic_v1",
        "adaptation": "Q=1 response-level head followed by evidence accumulation",
        "cache": str(cache_dir),
        "input_form": panel.metadata.input_form,
        "variant": panel.metadata.variant,
        "n_sources": n_classes,
        "n_prompts": n_prompts,
        "split": split,
        "n_scored_responses": int(len(scored)),
        "cost": audit_summary(
            json.loads((cache_dir / "manifest.json").read_text()).get("cost"),
            trainable_parameters=trainable_parameters,
            fit_seconds=[row["fit_seconds"] for row in fold_reports],
            fit_responses=fold_reports[0]["train_prompts"] * n_classes,
            score_seconds=[row["score_seconds"] for row in fold_reports],
            scored_responses=len(scored),
        ),
        "configuration": {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "feature_size": 384,
            "transformer_blocks": 3,
            "attention_heads": 4,
            "split_seed": split_seed,
            "train_seed": train_seed,
        },
        "folds": fold_reports,
        "metrics_by_grouping_seed": by_seed,
        "metrics_across_grouping_seeds": summary,
        "metrics_by_fold": by_fold,
        "metrics_across_folds": fold_summary,
        "complete": True,
    }
    _atomic_json(output_dir / "report.json", report)
    return report


def open_set(
    *,
    known_cache: Path,
    unknown_cache: Path,
    output: Path,
    artifacts_dir: Path,
    device: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    train_seed: int,
    **options: Any,
) -> dict[str, Any]:
    """Unknown-source rejection with the LLMmap classifier on cached embeddings."""
    from llm_api_provenance.tasks.open_set import evaluate

    known, unknown = EmbeddingPanel(known_cache), EmbeddingPanel(unknown_cache)
    prompt_ids = known.metadata.prompt_ids
    if (
        unknown.metadata.prompt_ids != prompt_ids
        or unknown.metadata.input_form != known.metadata.input_form
    ):
        raise ValueError("known and unknown embedding panels are not aligned")
    panels = {"known": known, "unknown": unknown}
    torch_device = torch.device(device)
    n_prompts = len(prompt_ids)

    def grid(panel: EmbeddingPanel) -> tuple[list[str], list[str]]:
        classes = panel.metadata.classes
        labels = [label for label in classes for _ in range(n_prompts)]
        return labels, prompt_ids * len(classes)

    def fit(train: np.ndarray, fold: int):
        model, _history = _fit(
            known,
            np.unique(train % n_prompts),
            device=torch_device,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=train_seed + fold * 100003,
        )

        def score(group: str, rows: np.ndarray) -> np.ndarray:
            # Score the full source-by-prompt grid, then pick the requested rows.
            panel = panels[group]
            positions = np.unique(rows % n_prompts)
            loader = _loader(
                panel,
                positions,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=False,
                seed=train_seed,
            )
            n_classes = len(panel.metadata.classes)
            lookup = np.full(n_classes * n_prompts, -1, dtype=np.int64)
            flat = _flat_indices(positions, n_classes, n_prompts)
            lookup[flat] = np.arange(len(flat))
            return _predict(model, loader, torch_device)[lookup[rows]]

        return score

    known_labels, known_ids = grid(known)
    unknown_labels, unknown_ids = grid(unknown)
    return evaluate(
        classes=known.metadata.classes,
        known_labels=known_labels,
        known_ids=known_ids,
        unknown_labels=unknown_labels,
        unknown_ids=unknown_ids,
        fit=fit,
        output=output,
        artifacts_dir=artifacts_dir,
        **options,
    )


def _load_fold_models(
    panel: EmbeddingPanel,
    checkpoints_dir: Path,
    device: torch.device,
) -> list[LLMmapClosedClassifier]:
    models = []
    for path in sorted(checkpoints_dir.glob("fold-*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            normalize_input_form(payload.get("input_form", "ur"))
            != panel.metadata.input_form
        ):
            raise ValueError(f"checkpoint input form mismatch in {path}")
        if payload["classes"] != panel.metadata.classes:
            raise ValueError(f"class roster mismatch in {path}")
        model = _new_model(panel, device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        models.append(model)
    if not models:
        raise FileNotFoundError(f"no LLMmap checkpoints under {checkpoints_dir}")
    return models


def evaluate_external(
    *,
    cache_dir: Path,
    checkpoints_dir: Path,
    output: Path,
    protocol: str,
    device: str,
    batch_size: int,
    num_workers: int,
    split_seed: int,
    budgets: tuple[int, ...],
    grouping_seeds: tuple[int, ...],
) -> dict[str, Any]:
    panel = EmbeddingPanel(cache_dir)
    torch_device = torch.device(device)
    models = _load_fold_models(panel, checkpoints_dir, torch_device)
    n_classes = len(panel.metadata.classes)
    n_prompts = len(panel.metadata.prompt_ids)
    positions = np.arange(n_prompts, dtype=np.int64)
    loader = _loader(
        panel,
        positions,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        seed=split_seed,
    )
    metrics: dict[str, Any]
    if protocol == "fold_model_ensemble":
        metrics = frozen_model_metrics(
            labels=[
                label for label in panel.metadata.classes for _ in range(n_prompts)
            ],
            classes=panel.metadata.classes,
            fold_log_posteriors=np.stack(
                [_predict(model, loader, torch_device) for model in models]
            ),
            budgets=budgets,
            grouping_seeds=grouping_seeds,
        )
    elif protocol == "prompt_matched_out_of_fold":
        if len(models) not in {1, 5}:
            raise ValueError(
                "prompt-matched evaluation requires one (train/test) or five "
                "(cross-validation) enrollment models"
            )
        row_logp = np.full((n_classes * n_prompts, n_classes), np.nan)
        fold_assignments = np.full(n_classes * n_prompts, -1, dtype=np.int16)
        folds = list(prompt_grouped_folds(panel.metadata.prompt_ids, 5, split_seed))
        # One model scores only the test prompts; five models cover all prompts.
        for fold_index, (model, (_train, test_positions)) in enumerate(
            zip(models, folds[: len(models)], strict=True)
        ):
            test_loader = _loader(
                panel,
                test_positions,
                batch_size=batch_size,
                num_workers=num_workers,
                shuffle=False,
                seed=split_seed,
            )
            flat_test = _flat_indices(test_positions, n_classes, n_prompts)
            row_logp[flat_test] = _predict(model, test_loader, torch_device)
            fold_assignments[flat_test] = fold_index
        scored = held_out_rows(
            fold_assignments,
            "cross_validation" if len(models) == 5 else "train_test",
        )
        if np.isnan(row_logp[scored]).any():
            raise AssertionError("incomplete prompt-matched predictions")
        row_logp, fold_assignments = row_logp[scored], fold_assignments[scored]
        labels = [label for label in panel.metadata.classes for _ in range(n_prompts)]
        labels = [labels[index] for index in scored]
        by_seed, summary = grouped_panel_metrics(
            labels=labels,
            classes=panel.metadata.classes,
            log_posteriors=row_logp,
            budgets=budgets,
            grouping_seeds=grouping_seeds,
        )
        strict_by_seed, strict_summary, by_fold, fold_summary = (
            grouped_oof_metrics_detailed(
                labels=labels,
                classes=panel.metadata.classes,
                fold_assignments=fold_assignments,
                log_posteriors=row_logp,
                budgets=budgets,
                grouping_seeds=grouping_seeds,
            )
        )
        metrics = {
            "metrics_by_grouping_seed": by_seed,
            "metrics_across_grouping_seeds": summary,
            "paper_reporting": "metrics_across_grouping_seeds",
            "paper_grouping_scope": (
                "source-wise groups after row-level prompt-matched OOF scoring"
            ),
            "strict_fold_local_metrics_by_grouping_seed": strict_by_seed,
            "strict_fold_local_metrics_across_grouping_seeds": strict_summary,
            "metrics_by_fold": by_fold,
            "metrics_across_folds": fold_summary,
        }
    else:
        raise ValueError(f"unknown external protocol: {protocol}")
    report = {
        "schema_version": 1,
        "protocol": "llmmap_no_retraining_external_v1",
        "cache": str(cache_dir),
        "input_form": panel.metadata.input_form,
        "fold_models": str(checkpoints_dir),
        "evaluation_protocol": protocol,
        "n_sources": n_classes,
        "n_prompts": n_prompts,
        **metrics,
        "retrained": False,
        "complete": True,
    }
    _atomic_json(output, report)
    return report


def _add_shared(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache")
    add_input_form_argument(cache)
    cache.add_argument("--data-root", type=Path, default=Path("data"))
    cache.add_argument("--variant", default="100-way")
    cache.add_argument("--benchmark", choices=("agent", "math"), required=True)
    cache.add_argument(
        "--cache-dir",
        dest="cache_dir",
        type=Path,
        required=True,
        help="embedding cache (typically under private/cache)",
    )
    cache.add_argument("--model", default="intfloat/multilingual-e5-large-instruct")
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--batch-size", type=int, default=256)
    cache.add_argument("--max-length", type=int, default=512)
    cache.add_argument("--max-response-chars", type=int, default=650)
    cache.add_argument("--max-response-tokens", type=int)
    cache.add_argument("--local-files-only", action="store_true")

    evaluate = commands.add_parser("evaluate")
    add_input_form_argument(evaluate)
    evaluate.add_argument("--cache-dir", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    _add_shared(evaluate)
    evaluate.add_argument("--epochs", type=int, default=6)
    evaluate.add_argument("--learning-rate", type=float, default=1e-4)
    evaluate.add_argument("--split", choices=EVALUATION_SPLITS, default="train_test")
    evaluate.add_argument("--n-splits", type=int, default=5)
    evaluate.add_argument("--split-seed", type=int, default=42)
    evaluate.add_argument("--train-seed", type=int, default=4242)
    evaluate.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    evaluate.add_argument(
        "--grouping-seeds",
        type=int,
        nargs="+",
        default=DEFAULT_GROUPING_SEEDS,
    )

    stress = commands.add_parser("stress")
    add_input_form_argument(stress)
    stress.add_argument("--cache-dir", type=Path, required=True)
    stress.add_argument("--checkpoints-dir", type=Path, required=True)
    stress.add_argument("--output", type=Path, required=True)
    stress.add_argument(
        "--protocol",
        choices=("fold_model_ensemble", "prompt_matched_out_of_fold"),
        required=True,
    )
    _add_shared(stress)
    stress.add_argument("--split-seed", type=int, default=42)
    stress.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    stress.add_argument(
        "--grouping-seeds",
        type=int,
        nargs="+",
        default=DEFAULT_GROUPING_SEEDS,
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.command != "cache":
        if EmbeddingPanel(args.cache_dir).metadata.input_form != args.input_form:
            raise ValueError("cache input form does not match --input-form")
    if args.command == "cache":
        max_chars = (
            None if args.max_response_tokens is not None else args.max_response_chars
        )
        cache_embeddings(
            data_root=args.data_root,
            variant=args.variant,
            benchmark=args.benchmark,
            output_dir=form_directory(args.cache_dir, args.input_form),
            model_name_or_path=args.model,
            device=args.device,
            batch_size=args.batch_size,
            max_length=args.max_length,
            max_response_chars=max_chars,
            max_response_tokens=args.max_response_tokens,
            local_files_only=args.local_files_only,
            input_form=args.input_form,
        )
    elif args.command == "evaluate":
        train_and_evaluate(
            cache_dir=args.cache_dir,
            output_dir=form_directory(args.output_dir, args.input_form),
            device=args.device,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            n_splits=args.n_splits,
            split_seed=args.split_seed,
            train_seed=args.train_seed,
            budgets=tuple(sorted(set(args.budgets))),
            grouping_seeds=tuple(dict.fromkeys(args.grouping_seeds)),
            split=args.split,
        )
    else:
        evaluate_external(
            cache_dir=args.cache_dir,
            checkpoints_dir=args.checkpoints_dir,
            output=form_file(args.output, args.input_form),
            protocol=args.protocol,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            split_seed=args.split_seed,
            budgets=tuple(sorted(set(args.budgets))),
            grouping_seeds=tuple(dict.fromkeys(args.grouping_seeds)),
        )


if __name__ == "__main__":
    main()
