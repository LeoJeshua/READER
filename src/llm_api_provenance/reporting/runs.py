"""Method-neutral result rows and CSV export for configured runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

COST_METRICS = (
    "trainable_parameters",
    "fit_seconds",
    "audit_parameters",
    "audit_seconds_per_response",
)


def metric_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(report.get("metrics"), list):
        return report["metrics"]
    rows = []
    for field, aggregation in (
        ("metrics_across_grouping_seeds", "grouping_seed"),
        ("metrics_across_folds", "fold"),
    ):
        for budget, metrics in report.get(field, {}).items():
            for metric, value in metrics.items():
                rows.append(
                    {
                        "aggregation": aggregation,
                        "budget": int(budget),
                        "metric": metric,
                        "value": value,
                    }
                )
    # The cost profile measured by the run itself: one row per quantity.
    for metric in COST_METRICS:
        value = (report.get("cost") or {}).get(metric)
        if value is not None:
            rows.append(
                {
                    "aggregation": "cost",
                    "budget": None,
                    "metric": metric,
                    "value": value,
                }
            )
    for method, result in report.get("methods", {}).items():
        for metric, value in result.get("summary", {}).items():
            rows.append(
                {
                    "aggregation": "pair_split",
                    "budget": None,
                    "metric": metric,
                    "value": value,
                    "method": method,
                }
            )
    return rows


def load_runs(root: Path):
    """Read completed configured runs, excluding stale reports after failed reruns."""
    for path in sorted(root.rglob("report.json")):
        status_path = path.parent / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("state") != "complete" or status.get("stage") == "extract":
                continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("result_schema") == 1 and report.get("complete"):
            yield path, report


def collect_rows(root: Path, split: str | None = None) -> list[dict[str, Any]]:
    """Collect metric rows; closed-set runs of different splits are never mixed."""
    runs = list(load_runs(root))
    splits = {report.get("split") for _path, report in runs} - {None}
    if split is None and len(splits) > 1:
        raise ValueError(
            f"{root} holds runs of several evaluation splits {sorted(splits)}; "
            "select one with --split"
        )
    rows = []
    for path, report in runs:
        if split is not None and report.get("split") not in {None, split}:
            continue
        config = report["experiment"]
        for metric in report["metrics"]:
            rows.append(
                {
                    # A run scored on another panel reports under that panel.
                    "dataset": report.get("benchmark") or config["dataset"]["name"],
                    "variant": config["dataset"].get("variant"),
                    "task": config["task"]["type"],
                    "mode": config["task"]["mode"],
                    "method": config["method"],
                    "name": config["name"],
                    "input_form": config["input_form"],
                    "component": config.get("method_options", {}).get(
                        "component", "dc-ac"
                    )
                    if config["method"] == "reader"
                    else None,
                    "split_protocol": report.get("split_protocol"),
                    "split": report.get("split"),
                    "origin": report.get("provenance", {}).get("origin", "run"),
                    **metric,
                    "report": str(path),
                }
            )
    return rows


def export_runs(root: Path, output: Path, split: str | None = None) -> int:
    rows = collect_rows(root, split)
    if not rows:
        raise ValueError("no complete configured-run metrics found")
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset",
        "variant",
        "task",
        "mode",
        "method",
        "name",
        "input_form",
        "component",
        "split_protocol",
        "split",
        "origin",
        "aggregation",
        "budget",
        "metric",
        "value",
        "report",
    ]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("private/outputs"))
    parser.add_argument(
        "--output", type=Path, default=Path("private/outputs/summary.csv")
    )
    parser.add_argument("--split", choices=("train_test", "cross_validation"))
    args = parser.parse_args(argv)
    count = export_runs(args.root, args.output, args.split)
    print(f"{count} metric rows written to {args.output}")


if __name__ == "__main__":
    main()
