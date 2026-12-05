"""Prompt-grouped closed-set source classification."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from llm_api_provenance.artifacts import atomic_json as _atomic_json
from llm_api_provenance.cost import audit_summary, timed
from llm_api_provenance.evaluation.grouped import grouped_oof_metrics_detailed
from llm_api_provenance.evaluation.protocol import (
    EVALUATION_SPLITS,
    evaluation_folds,
    held_out_rows,
)
from llm_api_provenance.features.io import FeatureBatch, load_features
from llm_api_provenance.inputs import (
    add_input_form_argument,
    metadata_input_form,
    require_input_form,
)
from llm_api_provenance.paths import form_directory, form_file
from llm_api_provenance.training.probe import fit_source_probe

DEFAULT_BUDGETS = (1, 5, 10, 20, 50, 100)
DEFAULT_GROUPING_SEEDS = (42, 43, 44)


def evaluate(
    feature_path: Path | FeatureBatch,
    output: Path,
    artifacts_dir: Path,
    *,
    budgets: tuple[int, ...],
    grouping_seeds: tuple[int, ...],
    n_splits: int,
    split_seed: int,
    device: str,
    split: str = "train_test",
    input_form: str | None = None,
) -> dict[str, Any]:
    batch = (
        feature_path
        if isinstance(feature_path, FeatureBatch)
        else load_features(feature_path)
    )
    if input_form is not None:
        require_input_form(batch.metadata, input_form)
    x = batch.features
    if x.ndim != 2:
        raise ValueError("closed-set evaluation requires an (N, D) feature matrix")
    labels = list(batch.labels)
    classes = sorted(set(labels))
    class_to_index = {label: index for index, label in enumerate(classes)}
    y = np.asarray([class_to_index[label] for label in labels], dtype=np.int64)
    folds = evaluation_folds(batch.sample_ids, n_splits, split_seed, split)
    oof_logp = np.full((len(x), len(classes)), np.nan, dtype=np.float32)
    fold_assignments = np.full(len(x), -1, dtype=np.int16)
    fold_reports = []

    for fold_index, (train_indices, test_indices) in enumerate(folds):
        (probe, diagnostics), fit_seconds = timed(
            lambda train=train_indices: fit_source_probe(
                x[train], y[train], classes, device=device
            )
        )
        test_logp, score_seconds = timed(
            lambda test=test_indices, probe=probe: probe.log_probabilities(x[test])
        )
        oof_logp[test_indices] = test_logp.astype(np.float32)
        fold_assignments[test_indices] = fold_index
        held_out_prompts = sorted({batch.sample_ids[index] for index in test_indices})
        probe.input_form = metadata_input_form(batch.metadata)
        probe.save(
            artifacts_dir / "probes" / f"fold-{fold_index}.npz",
            held_out_prompts=held_out_prompts,
        )
        fold_reports.append(
            {
                "fold": fold_index,
                "train_responses": int(len(train_indices)),
                "test_responses": int(len(test_indices)),
                "held_out_prompts": len(held_out_prompts),
                "fit": diagnostics,
                "fit_seconds": fit_seconds,
                "score_seconds": score_seconds,
            }
        )

    # Train/test keeps only the test rows; cross-validation keeps every row.
    scored = held_out_rows(fold_assignments, split)
    if np.isnan(oof_logp[scored]).any():
        raise AssertionError("held-out predictions are incomplete")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifacts_dir / "oof_log_posteriors.npz",
        input_form=np.asarray(metadata_input_form(batch.metadata) or ""),
        log_posteriors=oof_logp[scored],
        labels=y[scored],
        classes=np.asarray(classes, dtype=object),
        sample_ids=np.asarray(batch.sample_ids, dtype=object)[scored],
        fold_assignments=fold_assignments[scored],
    )

    by_seed, summary, by_fold, fold_summary = grouped_oof_metrics_detailed(
        labels=[labels[index] for index in scored],
        classes=classes,
        fold_assignments=fold_assignments[scored],
        log_posteriors=oof_logp[scored],
        budgets=budgets,
        grouping_seeds=grouping_seeds,
    )

    report = {
        "schema_version": 1,
        "protocol": "prompt_grouped_closed_set_v1",
        "feature_source": str(feature_path) if isinstance(feature_path, Path) else None,
        "input_form": metadata_input_form(batch.metadata),
        "n_responses": len(labels),
        "n_sources": len(classes),
        "n_prompts": len(set(batch.sample_ids)),
        "split": split,
        "n_scored_responses": int(len(scored)),
        "split_seed": split_seed,
        "grouping_seeds": list(grouping_seeds),
        "budgets": list(budgets),
        "probe": {
            "implementation": "full-batch PyTorch multinomial linear probe",
            "optimizer": "Adam",
            "learning_rate": 0.001,
            "steps": 40,
            "schedule": "cosine, horizon=100, eta_min=1e-5",
            "c_value": 1.0,
        },
        "evidence": "prior-corrected sum of per-response log posteriors",
        "cost": audit_summary(
            batch.metadata.get("cost"),
            trainable_parameters=(x.shape[1] + 1) * len(classes),
            fit_seconds=[row["fit_seconds"] for row in fold_reports],
            fit_responses=fold_reports[0]["train_responses"],
            score_seconds=[row["score_seconds"] for row in fold_reports],
            scored_responses=len(scored),
        ),
        "folds": fold_reports,
        "metrics_by_grouping_seed": by_seed,
        "metrics_across_grouping_seeds": summary,
        "metrics_by_fold": by_fold,
        "metrics_across_folds": fold_summary,
        "complete": True,
    }
    _atomic_json(output, report)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument(
        "--grouping-seeds", type=int, nargs="+", default=DEFAULT_GROUPING_SEEDS
    )
    parser.add_argument("--split", choices=EVALUATION_SPLITS, default="train_test")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    evaluate(
        args.features,
        form_file(args.output, args.input_form),
        form_directory(args.artifacts_dir, args.input_form),
        budgets=tuple(sorted(set(args.budgets))),
        grouping_seeds=tuple(dict.fromkeys(args.grouping_seeds)),
        n_splits=args.n_splits,
        split_seed=args.split_seed,
        device=args.device,
        split=args.split,
        input_form=args.input_form,
    )


if __name__ == "__main__":
    main()
