"""Confidence intervals and paired tests for temporal-control predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from llm_api_provenance.artifacts import atomic_json as _atomic_json

SCHEMA_VERSION = 1
PROTOCOL = "cluster_bootstrap_paired_signflip_v1"
DYNAMIC_COMPARISONS = (
    ("dct_q2", "mean_pool"),
    ("dct_q2", "final_token"),
    ("dct_q2", "max_pool"),
    ("dct_q2", "mean_final_pool"),
    ("dct_q2", "mean_max_pool"),
    ("dct_q2", "final_max_pool"),
    ("dct_q2", "learned_temporal_h2"),
    ("dct_q2", "dct_q4"),
    ("dct_q2", "dct_q8"),
    ("mean_pool", "learned_temporal_h1"),
)


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    rng: np.random.Generator,
    n_samples: int,
) -> list[float]:
    means = np.empty(n_samples, dtype=np.float64)
    chunk_size = 1000
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        indices = rng.integers(
            0,
            len(values),
            size=(stop - start, len(values)),
        )
        means[start:stop] = values[indices].mean(axis=1)
    return [
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    ]


def _signflip_pvalue(
    differences: np.ndarray,
    *,
    rng: np.random.Generator,
    n_permutations: int,
) -> float:
    observed = abs(float(differences.mean()))
    exceed = 0
    chunk_size = 1000
    for start in range(0, n_permutations, chunk_size):
        count = min(chunk_size, n_permutations - start)
        signs = rng.integers(
            0,
            2,
            size=(count, len(differences)),
            dtype=np.int8,
        )
        signs = signs.astype(np.float32) * 2.0 - 1.0
        permuted = np.abs((signs * differences[None, :]).mean(axis=1))
        exceed += int(np.count_nonzero(permuted >= observed - 1e-12))
    return float((exceed + 1) / (n_permutations + 1))


def _holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(np.asarray(pvalues))
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    running = 0.0
    total = len(pvalues)
    for rank, index in enumerate(order):
        value = min(1.0, (total - rank) * pvalues[int(index)])
        running = max(running, value)
        adjusted[int(index)] = running
    return adjusted.tolist()


def _cluster_correctness(
    labels: np.ndarray,
    predictions: np.ndarray,
    split_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    keys = np.column_stack((split_ids, labels))
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    correct = (labels == predictions).astype(np.float64)
    sums = np.bincount(inverse, weights=correct)
    counts = np.bincount(inverse)
    return unique_keys, sums / counts


def _dynamic_statistics(
    prediction_paths: list[Path],
    *,
    bootstrap_samples: int,
    permutations: int,
    seed: int,
) -> dict:
    proxy_reports: dict[str, dict] = {}
    raw_tests: list[dict] = []
    aggregate_differences: dict[tuple[int, str, str], list[np.ndarray]] = {}
    for proxy_index, path in enumerate(prediction_paths):
        proxy = path.stem.replace("_predictions", "")
        with np.load(path, allow_pickle=False) as data:
            proxy_report: dict[str, dict] = {}
            for k in (1, 100):
                methods = sorted(
                    {
                        key[: -len(f"_k{k}_labels")]
                        for key in data.files
                        if key.endswith(f"_k{k}_labels")
                    }
                )
                method_report: dict[str, dict] = {}
                clusters_by_method: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for method in methods:
                    prefix = f"{method}_k{k}"
                    labels = np.asarray(
                        data[f"{prefix}_labels"],
                        dtype=np.int64,
                    )
                    predictions = np.asarray(
                        data[f"{prefix}_predictions"],
                        dtype=np.int64,
                    )
                    split_ids = np.asarray(
                        data[f"{prefix}_fold_ids"],
                        dtype=np.int64,
                    )
                    keys, cluster_accuracy = _cluster_correctness(
                        labels,
                        predictions,
                        split_ids,
                    )
                    clusters_by_method[method] = (
                        keys,
                        cluster_accuracy,
                    )
                    rng = np.random.default_rng(seed + proxy_index * 1009 + k * 17)
                    method_report[method] = {
                        "n_predictions": int(len(labels)),
                        "n_fold_source_clusters": int(len(keys)),
                        "accuracy": float(np.mean(labels == predictions)),
                        "accuracy_cluster_bootstrap_95ci": (
                            _bootstrap_mean_ci(
                                cluster_accuracy,
                                rng=rng,
                                n_samples=bootstrap_samples,
                            )
                        ),
                        "macro_f1": float(
                            f1_score(
                                labels,
                                predictions,
                                average="macro",
                            )
                        ),
                    }
                comparisons: list[dict] = []
                for comparison_index, (method_a, method_b) in enumerate(
                    DYNAMIC_COMPARISONS
                ):
                    if (
                        method_a not in clusters_by_method
                        or method_b not in clusters_by_method
                    ):
                        continue
                    keys_a, accuracy_a = clusters_by_method[method_a]
                    keys_b, accuracy_b = clusters_by_method[method_b]
                    if not np.array_equal(keys_a, keys_b):
                        raise ValueError(
                            f"{proxy} K={k}: cluster ordering differs for "
                            f"{method_a} and {method_b}"
                        )
                    differences = accuracy_a - accuracy_b
                    rng = np.random.default_rng(
                        seed + proxy_index * 1009 + k * 17 + comparison_index * 7919
                    )
                    row = {
                        "method_a": method_a,
                        "method_b": method_b,
                        "accuracy_delta_a_minus_b": float(differences.mean()),
                        "delta_cluster_bootstrap_95ci": _bootstrap_mean_ci(
                            differences,
                            rng=rng,
                            n_samples=bootstrap_samples,
                        ),
                        "paired_cluster_signflip_p_raw": _signflip_pvalue(
                            differences,
                            rng=rng,
                            n_permutations=permutations,
                        ),
                        "n_fold_source_clusters": int(len(differences)),
                    }
                    comparisons.append(row)
                    raw_tests.append(row)
                    aggregate_differences.setdefault(
                        (k, method_a, method_b),
                        [],
                    ).append(differences)
                proxy_report[str(k)] = {
                    "methods": method_report,
                    "comparisons": comparisons,
                }
            proxy_reports[proxy] = proxy_report

    adjusted = _holm_adjust(
        [float(row["paired_cluster_signflip_p_raw"]) for row in raw_tests]
    )
    for row, p_adjusted in zip(raw_tests, adjusted, strict=True):
        row["paired_cluster_signflip_p_holm"] = p_adjusted
        low, high = row["delta_cluster_bootstrap_95ci"]
        row["significant_0_05"] = bool(p_adjusted < 0.05 and (low > 0 or high < 0))

    aggregate_reports: dict[str, dict] = {}
    for aggregate_index, (
        (k, method_a, method_b),
        values,
    ) in enumerate(sorted(aggregate_differences.items())):
        if len(values) != len(prediction_paths):
            continue
        differences = np.concatenate(values)
        rng = np.random.default_rng(seed + 1_000_003 + aggregate_index * 7919)
        key = f"k{k}:{method_a}-vs-{method_b}"
        aggregate_reports[key] = {
            "K": k,
            "method_a": method_a,
            "method_b": method_b,
            "n_proxies": len(values),
            "n_fold_source_clusters": int(len(differences)),
            "accuracy_delta_a_minus_b": float(differences.mean()),
            "delta_cluster_bootstrap_95ci": _bootstrap_mean_ci(
                differences,
                rng=rng,
                n_samples=bootstrap_samples,
            ),
            "paired_cluster_signflip_p_raw": _signflip_pvalue(
                differences,
                rng=rng,
                n_permutations=permutations,
            ),
        }
    aggregate_adjusted = _holm_adjust(
        [
            float(row["paired_cluster_signflip_p_raw"])
            for row in aggregate_reports.values()
        ]
    )
    for row, p_adjusted in zip(
        aggregate_reports.values(),
        aggregate_adjusted,
        strict=True,
    ):
        row["paired_cluster_signflip_p_holm"] = p_adjusted
        low, high = row["delta_cluster_bootstrap_95ci"]
        row["significant_0_05"] = bool(p_adjusted < 0.05 and (low > 0 or high < 0))
    return {
        "proxies": proxy_reports,
        "four_proxy_aggregate": aggregate_reports,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dynamic-predictions",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--permutations", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not args.dynamic_predictions:
        parser.error("provide at least one --dynamic-predictions input")
    if args.output_json.exists():
        print(f"[statistics] skip existing {args.output_json}", flush=True)
        return
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "bootstrap_samples": args.bootstrap_samples,
        "signflip_permutations": args.permutations,
        "random_seed": args.seed,
        "multiple_testing": (
            "Holm family-wise correction across all reported comparisons "
            "within each experiment family"
        ),
    }
    if args.dynamic_predictions:
        payload["dynamic"] = _dynamic_statistics(
            args.dynamic_predictions,
            bootstrap_samples=args.bootstrap_samples,
            permutations=args.permutations,
            seed=args.seed,
        )
    payload["complete"] = True
    _atomic_json(args.output_json, payload)
    print(f"[statistics] wrote {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
