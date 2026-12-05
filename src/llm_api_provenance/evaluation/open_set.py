"""Leakage-free calibration and packet-level open-set metrics."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import roc_auc_score

METRICS = (
    "known_attribution_accuracy",
    "known_acceptance",
    "unknown_rejection",
    "unknown_detection_auroc",
    "known_correct_acceptance",
    "accepted_known_accuracy",
)
DECISION_MODES = ("aggregate_then_reject", "response_majority_vote")


def rotation_indices(assignments, test_fold):
    assignments = np.asarray(assignments)
    if set(assignments.tolist()) != set(range(5)) or test_fold not in range(5):
        raise ValueError("Exactly five nonempty prompt folds are required")
    cal_fold = (test_fold + 1) % 5
    train = np.flatnonzero((assignments != test_fold) & (assignments != cal_fold))
    calibration = np.flatnonzero(assignments == cal_fold)
    test = np.flatnonzero(assignments == test_fold)
    inner = []
    for inner_fold in sorted(set(assignments[train])):
        inner.append(
            (
                train[assignments[train] != inner_fold],
                train[assignments[train] == inner_fold],
            )
        )
    return train, calibration, test, inner


def packet_scores(logp, labels, sample_ids, classes, k, *, random_seed=None):
    """Use identical packets across methods. Larger scores mean more known-like."""
    logp = np.asarray(logp, dtype=np.float64)
    labels, sample_ids = np.asarray(labels), np.asarray(sample_ids)
    if (
        k < 1
        or logp.shape != (len(labels), len(classes))
        or len(sample_ids) != len(labels)
    ):
        raise ValueError("Misaligned packet inputs")
    if not np.isfinite(logp).all():
        raise ValueError("Nonfinite log probabilities")
    if not np.allclose(np.exp(logp).sum(1), 1, atol=2e-5):
        raise ValueError("Scores must be normalized log probabilities")
    mapping = {name: i for i, name in enumerate(classes)}
    sums, sources, targets, packets, response_scores = [], [], [], [], []
    for source in sorted(set(labels.tolist())):
        indices = np.flatnonzero(labels == source)
        indices = indices[np.argsort(sample_ids[indices], kind="stable")]
        if len(set(sample_ids[indices])) != len(indices) or len(indices) % k:
            raise ValueError(
                "Packets require unique prompts and an exact multiple of K"
            )
        for group in indices.reshape(-1, k):
            sums.append(logp[group].sum(0))
            response_scores.append(logp[group].max(1))
            sources.append(source)
            targets.append(mapping.get(source, -1))
            packets.append(sample_ids[group].tolist())
    sums = np.stack(sums)
    winners = sums.argmax(1)
    best = sums[np.arange(len(sums)), winners]
    # Keep log MSP in log space. This preserves the small distance from one
    # when a K=100 posterior would otherwise round to 1 in float32.
    other = sums - best[:, None]
    other[np.arange(len(sums)), winners] = -np.inf
    log_msp = -np.log1p(np.exp(other).sum(1))
    predicted = (
        winners
        if random_seed is None
        else np.random.default_rng(random_seed).integers(
            0, len(classes), size=len(sums)
        )
    )
    return {
        "scores": {"mean_log_support": best / k, "bea_log_msp": log_msp},
        "predicted": predicted,
        "correct": predicted == np.asarray(targets),
        "sources": np.asarray(sources),
        "prompt_packets": packets,
        "response_log_msp": np.stack(response_scores),
    }


def majority_vote_scores(packets, response_threshold):
    """Known-like score: fraction of individually accepted replies in a packet.

    Accept at >= 0.5, so an exact voting tie accepts. The response threshold
    is calibrated at K=1 and remains unchanged for every packet size.
    """
    return np.mean(packets["response_log_msp"] >= response_threshold, axis=1)


def calibrate_decisions(known, unknown, k, scores, rules, decision_modes):
    """Calibrate the crossed design using calibration packets only."""
    if set(decision_modes) - set(DECISION_MODES):
        raise ValueError("Unknown rejection decision mode")
    for panel in (known, unknown):
        if panel["response_log_msp"].shape[1] != k:
            raise ValueError("Calibration packet size does not match K")
    conditions = []
    if "aggregate_then_reject" in decision_modes:
        for score in scores:
            for rule in rules:
                conditions.append(
                    {
                        "k": k,
                        "decision_mode": "aggregate_then_reject",
                        "score": score,
                        "threshold_rule": rule,
                        "calibration_level": "packet",
                        "calibration": calibrate_threshold(
                            known["scores"][score], unknown["scores"][score], rule
                        ),
                    }
                )
    if "response_majority_vote" in decision_modes:
        for rule in rules:
            response_calibration = calibrate_threshold(
                known["response_log_msp"].ravel(),
                unknown["response_log_msp"].ravel(),
                rule,
            )
            threshold = response_calibration["threshold"]
            ka = float(np.mean(majority_vote_scores(known, threshold) >= 0.5))
            ur = float(np.mean(majority_vote_scores(unknown, threshold) < 0.5))
            conditions.append(
                {
                    "k": k,
                    "decision_mode": "response_majority_vote",
                    "score": "accepted_response_fraction",
                    "threshold_rule": rule,
                    "calibration_level": "response",
                    "response_calibration": response_calibration,
                    "calibration": {
                        "threshold": 0.5,
                        "rule": "fixed_majority_accept_ties",
                        "known_acceptance": ka,
                        "unknown_rejection": ur,
                        "balanced_accuracy": (ka + ur) / 2,
                        "n_known": len(known["predicted"]),
                        "n_unknown": len(unknown["predicted"]),
                    },
                }
            )
    return conditions


def evaluate_decision(known, unknown, condition):
    """Apply a frozen calibration condition; source attribution stays BEA."""
    if condition["decision_mode"] == "response_majority_vote":
        threshold = condition["response_calibration"]["threshold"]
        known_score = majority_vote_scores(known, threshold)
        unknown_score = majority_vote_scores(unknown, threshold)
    elif condition["decision_mode"] == "aggregate_then_reject":
        known_score = known["scores"][condition["score"]]
        unknown_score = unknown["scores"][condition["score"]]
    else:
        raise ValueError("Unknown rejection decision mode")
    return test_metrics(
        known_score,
        unknown_score,
        known["correct"],
        condition["calibration"]["threshold"],
    )


def calibrate_threshold(known, unknown, rule):
    known, unknown = (
        np.asarray(known, dtype=np.float64),
        np.asarray(unknown, dtype=np.float64),
    )
    if (
        not len(known)
        or not len(unknown)
        or not np.isfinite(np.r_[known, unknown]).all()
    ):
        raise ValueError("Calibration needs nonempty finite known and unknown scores")
    if rule == "balanced_calibration":
        candidates = np.unique(np.r_[known, unknown])
        candidates = np.r_[candidates, np.nextafter(candidates[-1], np.inf)]
        ka = 1 - np.searchsorted(np.sort(known), candidates, side="left") / len(known)
        ur = np.searchsorted(np.sort(unknown), candidates, side="left") / len(unknown)
        balanced = (ka + ur) / 2
        # Candidates ascend, so the first maximum has the highest acceptance.
        # Tolerance makes mathematically equal rational rates tie consistently.
        index = np.flatnonzero(
            np.isclose(balanced, balanced.max(), atol=1e-12, rtol=0)
        )[0]
        threshold = float(candidates[index])
    elif rule == "known_calibration_95":
        threshold = float(np.sort(known)[len(known) - math.ceil(0.95 * len(known))])
    elif rule in {"unknown_calibration_gt95", "unknown_calibration_95"}:
        # Reject score < threshold. Move just above the order statistic to
        # reject floor(0.95 * n) + 1 unknown packets, including all tied scores.
        # Integer arithmetic preserves the strict >95% target exactly.
        index = (
            (95 * len(unknown)) // 100
            if rule == "unknown_calibration_gt95"
            else (95 * len(unknown) + 99) // 100 - 1
        )
        threshold = float(np.nextafter(np.sort(unknown)[index], np.inf))
    else:
        raise ValueError(rule)
    known_acceptance = float(np.mean(known >= threshold))
    unknown_rejection = float(np.mean(unknown < threshold))
    return {
        "threshold": threshold,
        "known_acceptance": known_acceptance,
        "unknown_rejection": unknown_rejection,
        "balanced_accuracy": (known_acceptance + unknown_rejection) / 2,
        "n_known": len(known),
        "n_unknown": len(unknown),
        "rule": rule,
    }


def test_metrics(known, unknown, known_correct, threshold):
    known, unknown = np.asarray(known), np.asarray(unknown)
    correct = np.asarray(known_correct, dtype=bool)
    if len(known) != len(correct) or not len(known) or not len(unknown):
        raise ValueError("Invalid test packets")
    accepted = known >= threshold
    return {
        "known_attribution_accuracy": float(correct.mean()),
        "known_acceptance": float(accepted.mean()),
        "unknown_rejection": float(np.mean(unknown < threshold)),
        "unknown_detection_auroc": float(
            roc_auc_score(
                np.r_[np.zeros(len(known)), np.ones(len(unknown))],
                -np.r_[known, unknown],
            )
        ),
        "known_correct_acceptance": float(np.mean(correct & accepted)),
        "accepted_known_accuracy": float(correct[accepted].mean())
        if accepted.any()
        else None,
        "n_known_packets": len(known),
        "n_unknown_packets": len(unknown),
    }


def summarize_folds(method, folds):
    def condition(row):
        return (
            row["k"],
            row.get("decision_mode", "aggregate_then_reject"),
            row["score"],
            row["threshold_rule"],
        )

    conditions = sorted({condition(r) for f in folds for r in f["rows"]})
    rows = []
    for k, mode, score, rule in conditions:
        selected = [
            r
            for f in folds
            for r in f["rows"]
            if condition(r) == (k, mode, score, rule)
        ]
        item = {
            "method": method,
            "k": k,
            "decision_mode": mode,
            "score": score,
            "threshold_rule": rule,
            "n_folds": len(selected),
        }
        for metric in METRICS:
            values = [r[metric] for r in selected if r[metric] is not None]
            item[metric + "_mean"] = float(np.mean(values)) if values else None
            item[metric + "_std"] = float(np.std(values)) if values else None
            item[metric + "_valid_folds"] = len(values)
        rows.append(item)
    return rows
