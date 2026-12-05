"""Evaluate model relationship features on explicit pair splits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _summary(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    output = {}
    for metric in ("accuracy", "precision", "recall", "f1", "auc"):
        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
        output[f"{metric}_mean"] = float(values.mean())
        output[f"{metric}_std"] = float(values.std(ddof=0))
    return output


def evaluate_pair_features(
    pairs: Sequence[dict[str, Any]],
    split_payload: Mapping[str, Any],
    features: Mapping[str, np.ndarray],
    *,
    svm_c: float = 1.0,
) -> dict[str, Any]:
    pair_lookup = {str(row["pair_id"]): index for index, row in enumerate(pairs)}
    if len(pair_lookup) != len(pairs):
        raise ValueError("duplicate pair identifiers")
    labels = np.asarray([int(row["label"]) for row in pairs], dtype=np.int64)
    reports = {}
    for method, raw_values in features.items():
        values = np.asarray(raw_values, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
        if len(values) != len(pairs):
            raise ValueError(f"{method}: pair feature count differs")
        split_rows = []
        for split in split_payload["splits"]:
            train = np.asarray(
                [pair_lookup[value] for value in split["train_pair_ids"]],
                dtype=np.int64,
            )
            test = np.asarray(
                [pair_lookup[value] for value in split["test_pair_ids"]],
                dtype=np.int64,
            )
            scaler = StandardScaler().fit(values[train])
            classifier = SVC(kernel="linear", C=svm_c).fit(
                scaler.transform(values[train]),
                labels[train],
            )
            transformed = scaler.transform(values[test])
            prediction = classifier.predict(transformed)
            decision = classifier.decision_function(transformed)
            truth = labels[test]
            split_rows.append(
                {
                    "split_id": int(split["split_id"]),
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                    "accuracy": float(accuracy_score(truth, prediction)),
                    "precision": float(
                        precision_score(truth, prediction, zero_division=0)
                    ),
                    "recall": float(recall_score(truth, prediction, zero_division=0)),
                    "f1": float(f1_score(truth, prediction, zero_division=0)),
                    "auc": float(roc_auc_score(truth, decision)),
                }
            )
        reports[method] = {
            "feature_dimension": int(values.shape[1]),
            "summary": _summary(split_rows),
            "splits": split_rows,
        }
    return reports
