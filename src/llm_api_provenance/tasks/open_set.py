"""Unknown-source rejection on top of closed-set attribution.

A deployed auditor also sees sources that were never enrolled. Each rotation
therefore uses three disjoint prompt folds and three disjoint source groups:

* the classifier is fitted on enrolled sources and the training prompts;
* the rejection threshold is calibrated on the calibration prompts, using
  enrolled sources and the unknown *calibration* sources;
* decisions are reported on the test prompts, using enrolled sources and the
  unknown *test* sources, which never influence fitting or calibration.

``train_test`` runs the rotation whose test prompts are the released test
split: the next fold calibrates and the remaining three folds train.
``cross_validation`` runs all five rotations, as reported in the paper.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from llm_api_provenance.artifacts import atomic_json
from llm_api_provenance.evaluation.open_set import (
    DECISION_MODES,
    calibrate_decisions,
    evaluate_decision,
    packet_scores,
    rotation_indices,
    summarize_folds,
)
from llm_api_provenance.evaluation.protocol import (
    EVALUATION_SPLITS,
    prompt_grouped_folds,
)
from llm_api_provenance.features.io import FeatureBatch

DEFAULT_BUDGETS = (1, 5, 10, 20, 50, 100)
SCORES = ("mean_log_support", "bea_log_msp")
THRESHOLD_RULES = (
    "unknown_calibration_gt95",
    "unknown_calibration_95",
    "known_calibration_95",
    "balanced_calibration",
)
# The setting reported in the paper: reject when the mean log support of the
# best enrolled source falls below the lowest threshold that rejects more
# than 95% of the unknown calibration packets.
DEFAULT_SCORES = ("mean_log_support",)
DEFAULT_THRESHOLD_RULES = ("unknown_calibration_gt95",)
DEFAULT_DECISION_MODES = ("aggregate_then_reject",)
N_FOLDS = 5

# ``fit(train_rows, fold)`` returns ``score(group, rows)``, which gives the class
# log probabilities of the ``known`` or ``unknown`` rows in the requested order.
Scorer = Callable[[str, np.ndarray], np.ndarray]


def evaluate(
    *,
    classes: Sequence[str],
    known_labels: Sequence[str],
    known_ids: Sequence[str],
    unknown_labels: Sequence[str],
    unknown_ids: Sequence[str],
    calibration_sources: Sequence[str],
    test_sources: Sequence[str],
    fit: Callable[[np.ndarray, int], Scorer],
    output: Path,
    artifacts_dir: Path,
    method: str = "",
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    scores: Sequence[str] = DEFAULT_SCORES,
    threshold_rules: Sequence[str] = DEFAULT_THRESHOLD_RULES,
    decision_modes: Sequence[str] = DEFAULT_DECISION_MODES,
    split: str = "train_test",
    split_seed: int = 42,
) -> dict[str, Any]:
    if split not in EVALUATION_SPLITS:
        raise ValueError(f"split must be one of {EVALUATION_SPLITS}")
    if set(scores) - set(SCORES) or set(threshold_rules) - set(THRESHOLD_RULES):
        raise ValueError("unknown open-set score or threshold rule")
    if set(decision_modes) - set(DECISION_MODES):
        raise ValueError("unknown rejection decision mode")
    classes = list(classes)
    known_labels, unknown_labels = np.asarray(known_labels), np.asarray(unknown_labels)
    known_ids, unknown_ids = np.asarray(known_ids), np.asarray(unknown_ids)
    calibration, held_out = set(calibration_sources), set(test_sources)
    if set(known_labels.tolist()) != set(classes):
        raise ValueError("known responses and the class roster differ")
    if calibration & held_out or (calibration | held_out) & set(classes):
        raise ValueError("known, calibration and test sources must be disjoint")
    if set(unknown_labels.tolist()) != calibration | held_out:
        raise ValueError("unknown responses must cover exactly the unknown sources")
    prompts = sorted(set(known_ids.tolist()))
    if set(unknown_ids.tolist()) - set(prompts):
        raise ValueError("unknown responses use prompts outside the known panel")
    fold_of = {
        prompts[index]: fold
        for fold, (_train, held) in enumerate(
            prompt_grouped_folds(prompts, N_FOLDS, split_seed)
        )
        for index in held
    }
    known_fold = np.asarray([fold_of[prompt] for prompt in known_ids])
    unknown_fold = np.asarray([fold_of[prompt] for prompt in unknown_ids])
    is_calibration = np.isin(unknown_labels, sorted(calibration))

    folds = []
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(N_FOLDS) if split == "cross_validation" else (0,):
        train, known_cal, known_test, _inner = rotation_indices(known_fold, fold)
        calibration_fold = (fold + 1) % N_FOLDS
        rows = {
            "known_cal": known_cal,
            "known_test": known_test,
            "unknown_cal": np.flatnonzero(
                is_calibration & (unknown_fold == calibration_fold)
            ),
            "unknown_test": np.flatnonzero(~is_calibration & (unknown_fold == fold)),
        }
        score = fit(train, fold)
        archive: dict[str, np.ndarray] = {}
        for name, indices in rows.items():
            group = "known" if name.startswith("known") else "unknown"
            logp = np.asarray(score(group, indices), dtype=np.float64)
            if logp.shape != (len(indices), len(classes)) or not (
                np.isfinite(logp).all()
            ):
                raise ValueError(f"invalid {name} predictions in rotation {fold}")
            labels = known_labels if group == "known" else unknown_labels
            ids = known_ids if group == "known" else unknown_ids
            archive[f"{name}_logp"] = logp
            archive[f"{name}_labels"] = labels[indices]
            archive[f"{name}_prompt_ids"] = ids[indices]
        del score

        def packets(name: str, k: int, archive=archive) -> dict[str, Any]:
            return packet_scores(
                archive[f"{name}_logp"],
                archive[f"{name}_labels"],
                archive[f"{name}_prompt_ids"],
                classes,
                k,
            )

        # Freeze every threshold before any test packet is scored.
        thresholds = [
            condition
            for k in budgets
            for condition in calibrate_decisions(
                packets("known_cal", k),
                packets("unknown_cal", k),
                k,
                list(scores),
                list(threshold_rules),
                list(decision_modes),
            )
        ]
        results = []
        for k in budgets:
            known, unknown = packets("known_test", k), packets("unknown_test", k)
            results += [
                {**condition, **evaluate_decision(known, unknown, condition)}
                for condition in thresholds
                if condition["k"] == k
            ]
        np.savez_compressed(
            artifacts_dir / f"rotation-{fold}-predictions.npz", **archive
        )
        folds.append(
            {
                "fold": fold,
                "calibration_fold": calibration_fold,
                "train_responses": int(len(train)),
                "panel_sizes": {name: int(len(ix)) for name, ix in rows.items()},
                "rows": results,
            }
        )

    report = {
        "schema_version": 1,
        "protocol": "open_set_rejection_v1",
        "method": method,
        "split": split,
        "split_seed": split_seed,
        "n_known_sources": len(classes),
        "n_unknown_calibration_sources": len(calibration),
        "n_unknown_test_sources": len(held_out),
        "budgets": list(budgets),
        "scores": list(scores),
        "threshold_rules": list(threshold_rules),
        "decision_modes": list(decision_modes),
        "test_used_for_calibration": False,
        "folds": folds,
        "rows": summarize_folds(method, folds),
        "complete": True,
    }
    atomic_json(output, report)
    return report


def evaluate_features(
    known: FeatureBatch,
    unknown: FeatureBatch,
    output: Path,
    artifacts_dir: Path,
    *,
    device: str,
    **options: Any,
) -> dict[str, Any]:
    """Open-set evaluation of a linear source probe on fixed fingerprints."""
    from llm_api_provenance.training.probe import fit_source_probe

    if known.features.ndim != 2 or unknown.features.ndim != 2:
        raise ValueError("open-set evaluation requires (N, D) feature matrices")
    classes = sorted(set(known.labels))
    index = {label: position for position, label in enumerate(classes)}
    targets = np.asarray([index[label] for label in known.labels], dtype=np.int64)
    features = {"known": known.features, "unknown": unknown.features}

    def fit(train: np.ndarray, _fold: int) -> Scorer:
        probe, _diagnostics = fit_source_probe(
            known.features[train], targets[train], classes, device=device
        )
        return lambda group, rows: probe.log_probabilities(features[group][rows])

    return evaluate(
        classes=classes,
        known_labels=known.labels,
        known_ids=known.sample_ids,
        unknown_labels=unknown.labels,
        unknown_ids=unknown.sample_ids,
        fit=fit,
        output=output,
        artifacts_dir=artifacts_dir,
        **options,
    )
