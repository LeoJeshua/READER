"""No-retraining evaluation on prompt-aligned and unseen-prompt panels."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from llm_api_provenance.artifacts import atomic_json as _atomic_json
from llm_api_provenance.evaluation.grouped import (
    frozen_model_metrics,
    grouped_oof_metrics_detailed,
    grouped_panel_metrics,
)
from llm_api_provenance.features.io import load_features
from llm_api_provenance.inputs import (
    add_input_form_argument,
    metadata_input_form,
    require_input_form,
)
from llm_api_provenance.paths import form_file
from llm_api_provenance.training.probe import LinearSourceProbe


def _load_probes(directory: Path) -> list[tuple[LinearSourceProbe, list[str]]]:
    paths = sorted(directory.glob("fold-*.npz"))
    if not paths:
        raise FileNotFoundError(f"no fold probes under {directory}")
    probes = [LinearSourceProbe.load(path) for path in paths]
    classes = [probe.classes for probe, _ in probes]
    if any(values != classes[0] for values in classes[1:]):
        raise ValueError("fold probes have different class rosters")
    return probes


def _prompt_matched_log_posteriors(
    features: np.ndarray,
    sample_ids: list[str],
    probes: list[tuple[LinearSourceProbe, list[str]]],
) -> tuple[np.ndarray, np.ndarray]:
    flat = features.reshape(len(features), -1)
    output = np.full((len(flat), len(probes[0][0].classes)), np.nan, dtype=np.float32)
    counts = np.zeros(len(flat), dtype=np.int8)
    fold_assignments = np.full(len(flat), -1, dtype=np.int16)
    ids = np.asarray(sample_ids, dtype=object)
    for fold_index, (probe, held_out_prompts) in enumerate(probes):
        indices = np.flatnonzero(np.isin(ids, held_out_prompts))
        output[indices] = probe.log_probabilities(flat[indices])
        counts[indices] += 1
        fold_assignments[indices] = fold_index
    # A single train/test probe scores the test prompts only; cross-validation
    # probes must cover every prompt exactly once.
    complete = np.all(counts == 1)
    if counts.max() > 1 or not counts.any() or (len(probes) > 1 and not complete):
        raise ValueError(
            "prompt-matched evaluation requires exactly one fold prediction "
            f"per response; observed {counts.min()}..{counts.max()}"
        )
    return output, fold_assignments


def _fold_model_log_posteriors(
    features: np.ndarray,
    probes: list[tuple[LinearSourceProbe, list[str]]],
) -> np.ndarray:
    flat = features.reshape(len(features), -1)
    return np.stack(
        [probe.log_probabilities(flat) for probe, _prompts in probes]
    ).astype(np.float32)


def evaluate_external(
    feature_path: Path,
    probes_dir: Path,
    output: Path,
    *,
    protocol: str,
    budgets: tuple[int, ...],
    grouping_seeds: tuple[int, ...],
    input_form: str | None = None,
    component: str | None = None,
) -> dict[str, Any]:
    """Score saved features with enrollment probes; nothing is refit.

    ``component`` selects the READER representation the probes were fitted on;
    leave it unset for the default DC-AC features and for other feature types.
    """
    batch = load_features(feature_path)
    if input_form is not None:
        require_input_form(batch.metadata, input_form)
    if component is not None:
        from llm_api_provenance.methods.reader_features import select_features

        batch = select_features(batch, component)
    probes = _load_probes(probes_dir)
    for probe, _ in probes:
        if probe.input_form != metadata_input_form(batch.metadata):
            raise ValueError("enrollment probe and external feature input forms differ")
    classes = probes[0][0].classes
    if set(batch.labels) != set(classes):
        raise ValueError("external panel and enrollment class rosters differ")
    metrics: dict[str, Any]
    if protocol == "prompt_matched_out_of_fold":
        row_logp, fold_assignments = _prompt_matched_log_posteriors(
            batch.features, batch.sample_ids, probes
        )
        scored = np.flatnonzero(fold_assignments >= 0)
        row_logp, fold_assignments = row_logp[scored], fold_assignments[scored]
        scored_labels = [batch.labels[index] for index in scored]
        # This global grouping is the paper's reporting protocol: every row is
        # held-out-scored first, after which fingerprints are sampled by source.
        by_seed, summary = grouped_panel_metrics(
            labels=scored_labels,
            classes=classes,
            log_posteriors=row_logp,
            budgets=budgets,
            grouping_seeds=grouping_seeds,
        )
        strict_by_seed, strict_summary, by_fold, fold_summary = (
            grouped_oof_metrics_detailed(
                labels=scored_labels,
                classes=classes,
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
    elif protocol == "fold_model_ensemble":
        metrics = frozen_model_metrics(
            labels=batch.labels,
            classes=classes,
            fold_log_posteriors=_fold_model_log_posteriors(batch.features, probes),
            budgets=budgets,
            grouping_seeds=grouping_seeds,
        )
    else:
        raise ValueError(f"unknown external evaluation protocol: {protocol}")
    report = {
        "input_form": metadata_input_form(batch.metadata),
        "schema_version": 1,
        "protocol": "reader_no_retraining_external_v1",
        "feature_source": str(feature_path),
        "fold_models": str(probes_dir),
        "evaluation_protocol": protocol,
        "enrollment_models": len(probes),
        "n_responses": len(batch.labels),
        "n_sources": len(classes),
        "n_prompts": len(set(batch.sample_ids)),
        "budgets": list(budgets),
        "grouping_seeds": list(grouping_seeds),
        **metrics,
        "retrained": False,
        "complete": True,
    }
    _atomic_json(output, report)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--probes-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        choices=("prompt_matched_out_of_fold", "fold_model_ensemble"),
        required=True,
    )
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=(1, 5, 10, 20, 50, 100)
    )
    parser.add_argument("--grouping-seeds", type=int, nargs="+", default=(42, 43, 44))
    args = parser.parse_args(argv)
    evaluate_external(
        args.features,
        args.probes_dir,
        form_file(args.output, args.input_form),
        protocol=args.protocol,
        input_form=args.input_form,
        budgets=tuple(sorted(set(args.budgets))),
        grouping_seeds=tuple(dict.fromkeys(args.grouping_seeds)),
    )


if __name__ == "__main__":
    main()
