"""READER-specific DC/AC representations for source and relationship tasks."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from llm_api_provenance.features.io import FeatureBatch, load_features


def select_features(batch: FeatureBatch, component: str = "dc-ac") -> FeatureBatch:
    features = batch.features
    if features.ndim != 3 or features.shape[1] != 2:
        raise ValueError("READER requires an (N, 2, D) DC/AC feature archive")
    if component == "dc":
        values = features[:, 0]
    elif component == "ac":
        values = features[:, 1]
    elif component == "dc-ac":
        values = features.reshape(len(features), -1)
    else:
        raise ValueError(f"unknown READER component: {component}")
    return replace(batch, features=values)


def _cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    numerator = np.einsum("ij,ij->i", left, right)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-12,
    )


def reader_pair_features(
    feature_path: Path,
    pairs: Sequence[dict[str, Any]],
) -> dict[str, np.ndarray]:
    batch = load_features(feature_path)
    grouped: dict[str, list[tuple[str, np.ndarray]]] = {}
    for sample_id, label, feature in zip(
        batch.sample_ids,
        batch.labels,
        batch.features,
        strict=True,
    ):
        grouped.setdefault(label, []).append((sample_id, feature))
    vectors = {}
    expected_ids: list[str] | None = None
    for label, rows in grouped.items():
        rows.sort(key=lambda value: value[0])
        ids = [sample_id for sample_id, _ in rows]
        if expected_ids is None:
            expected_ids = ids
        elif ids != expected_ids:
            raise ValueError(f"unaligned Bench-A prompt panel for {label}")
        vectors[label] = np.stack([feature for _, feature in rows])
    needed = {str(pair[key]) for pair in pairs for key in ("model_a", "model_b")}
    if set(vectors) != needed:
        raise ValueError("Bench-A feature and pair model rosters differ")
    dc = []
    ac = []
    for pair in pairs:
        left = vectors[str(pair["model_a"])]
        right = vectors[str(pair["model_b"])]
        dc.append(float(_cosine_rows(left[:, 0], right[:, 0]).mean()))
        ac.append(float(_cosine_rows(left[:, 1], right[:, 1]).mean()))
    dc_values = np.asarray(dc, dtype=np.float32)
    ac_values = np.asarray(ac, dtype=np.float32)
    return {
        "dc": dc_values[:, None],
        "ac": ac_values[:, None],
        "dc-ac": np.column_stack((dc_values, ac_values)),
    }
