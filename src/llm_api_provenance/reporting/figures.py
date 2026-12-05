"""Publication figures and tables from completed configured-run reports."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from llm_api_provenance.artifacts import atomic_json
from llm_api_provenance.reporting.runs import collect_rows, export_runs


def _filename(parts):
    return "--".join(
        re.sub(r"[^A-Za-z0-9_.-]+", "_", str(p)) for p in parts if p is not None
    )


def _display(value):
    labels = {
        "closed_set_multiclass": "Source attribution",
        "relationship_binary": "Model relationships",
        "grouping_seed": "Across grouping seeds",
        "fold": "Across folds",
        "pair_split": "Across pair splits",
        "pair_disjoint": "Pair-disjoint",
        "model_disjoint": "Model-disjoint",
        "family_disjoint": "Family-disjoint",
        "accuracy": "Accuracy",
        "macro_f1": "Macro-F1",
        "f1": "F1",
        "nll": "NLL",
        "auc": "AUROC",
        "reader": "READER",
        "dna_dynamic": "DNA",
        "dna_static": "DNA",
        "deberta": "DeBERTa",
        "llmmap": "LLMmap",
        "mpt": "MPT",
        "phylolm": "PhyloLM",
        "agent": "Agent",
        "bench-a-derived": "Bench-A",
        "math": "Math",
    }
    return labels.get(value, str(value).replace("_", " "))


def _label(row):
    form = row["input_form"]
    parts = [
        _display(row["method"]),
        row["name"],
        form.upper() if form else "Input unspecified",
    ]
    if row.get("component"):
        parts.append(row["component"].upper())
    return " / ".join(parts)


def render_diagnostics(root: Path, output_dir: Path):
    """Plot current diagnostic reports without converting them to historical layouts."""
    import matplotlib.pyplot as plt
    import numpy as np

    files, sources = [], []
    for path in sorted(root.rglob("report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if not report.get("complete") or report.get("result_schema") == 1:
            continue
        status = path.parent / "status.json"
        if (
            status.exists()
            and json.loads(status.read_text()).get("state") != "complete"
        ):
            continue
        rows = []
        xlabel = "Query budget K"
        for name, entry in report.get("methods", {}).items():
            for layer in entry.get("layers", []):
                xlabel = "Layer"
                for metric in ("accuracy", "macro_f1"):
                    rows.append(
                        {
                            "series": name,
                            "x": layer["layer"],
                            "metric": metric,
                            "aggregation": "fold",
                            "mean": layer[metric],
                            "std": float(np.std([f[metric] for f in layer["folds"]])),
                        }
                    )
        configurations = report.get("configs", {"response": report})
        for name, entry in configurations.items():
            if not isinstance(entry, dict):
                continue
            for field, aggregation in (
                ("metrics_across_grouping_seeds", "grouping_seed"),
                ("metrics_across_folds", "fold"),
            ):
                for budget, metrics in entry.get(field, {}).items():
                    for metric, mean in metrics.items():
                        if metric.endswith("_mean"):
                            key = metric.removesuffix("_mean")
                            rows.append(
                                {
                                    "series": name,
                                    "x": int(budget),
                                    "metric": key,
                                    "aggregation": aggregation,
                                    "mean": mean,
                                    "std": metrics.get(key + "_std", 0),
                                }
                            )
        if not rows:
            continue
        sources.append(str(path))
        prefix = "diagnostic--" + _filename(
            path.relative_to(root).with_suffix("").parts
        )
        table = output_dir / (prefix + ".csv")
        with table.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        files.append(table)
        groups = defaultdict(list)
        for row in rows:
            groups[(row["metric"], row["aggregation"])].append(row)
        for (metric, aggregation), values in groups.items():
            fig, ax = plt.subplots(figsize=(6, 3.5))
            series = defaultdict(list)
            for row in values:
                series[row["series"]].append(row)
            for index, (name, points) in enumerate(sorted(series.items())):
                points.sort(key=lambda row: row["x"] or 0)
                if points[0]["x"] is None:
                    ax.bar(index, points[0]["mean"], yerr=points[0]["std"], capsize=3)
                else:
                    ax.errorbar(
                        [r["x"] for r in points],
                        [r["mean"] for r in points],
                        yerr=[r["std"] for r in points],
                        label=name,
                        marker=".",
                        capsize=2,
                    )
            if values[0]["x"] is None:
                ax.set_xticks(range(len(series)), sorted(series))
            else:
                ax.legend(fontsize=7)
            ax.set(
                xlabel=xlabel,
                ylabel=metric,
                title=f"{path.relative_to(root)} / {aggregation}",
            )
            ax.grid(alpha=0.2)
            target = output_dir / f"{prefix}--{metric}--{aggregation}.pdf"
            fig.savefig(target, bbox_inches="tight")
            plt.close(fig)
            files.append(target)
    return files, sources


def render_capabilities(rows, capabilities: Path, output_dir: Path):
    import matplotlib.pyplot as plt
    import numpy as np
    import yaml
    from scipy.stats import pearsonr, spearmanr

    benchmarks = yaml.safe_load(capabilities.read_text(encoding="utf-8"))
    files = []
    points = defaultdict(list)
    for row in rows:
        if (
            row["method"] == "reader"
            and row["metric"] == "accuracy_mean"
            and row["aggregation"] == "grouping_seed"
            and row["budget"] in {1, 100}
        ):
            for benchmark, payload in benchmarks.items():
                if not isinstance(payload, dict) or row["name"] not in payload.get(
                    "scores", {}
                ):
                    continue
                key = (
                    benchmark,
                    row["dataset"],
                    row["variant"],
                    row["input_form"],
                    row["component"],
                    row["origin"],
                    row["split_protocol"],
                    row["budget"],
                )
                points[key].append(
                    (row["name"], payload["scores"][row["name"]], row["value"])
                )
    correlations = []
    for key, values in points.items():
        if len(values) < 2:
            continue
        x = np.asarray([p[1] for p in values])
        y = np.asarray([p[2] for p in values])
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.scatter(x, y)
        for name, xvalue, yvalue in values:
            ax.annotate(
                name,
                (xvalue, yvalue),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=6,
            )
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            pearson, spearman = (
                float(pearsonr(x, y).statistic),
                float(spearmanr(x, y).statistic),
            )
            ax.text(
                0.03,
                0.97,
                f"Pearson r={pearson:.2f}\nSpearman rho={spearman:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
            )
            correlations.append(
                {
                    "comparison": list(key),
                    "n": len(values),
                    "pearson": pearson,
                    "spearman": spearman,
                }
            )
        ax.set(
            xlabel=key[0],
            ylabel=f"Accuracy at K={key[-1]}",
            title=" / ".join(str(v) for v in key[1:-1] if v),
        )
        target = output_dir / ("capability--" + _filename(key) + ".pdf")
        fig.savefig(target, bbox_inches="tight")
        plt.close(fig)
        files.append(target)
    if correlations:
        target = output_dir / "capability_correlations.json"
        atomic_json(target, {"source": str(capabilities), "correlations": correlations})
        files.append(target)
    return files


def render_all(
    root: Path,
    output_dir: Path,
    *,
    capabilities: Path | None = None,
    split: str | None = None,
) -> dict:
    import matplotlib.pyplot as plt

    rows = collect_rows(root, split)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "metrics.csv"
    files = []
    if rows:
        export_runs(root, csv_path, split)
        files.append(csv_path)
    groups = defaultdict(list)
    deviations = {}
    for row in rows:
        identity = (row["report"], row["aggregation"], row["budget"], row["metric"])
        deviations[identity] = row["value"]
        if row["metric"].endswith("_mean"):
            key = tuple(
                row[k]
                for k in (
                    "dataset",
                    "variant",
                    "task",
                    "mode",
                    "split_protocol",
                    "origin",
                    "aggregation",
                )
            )
            groups[(*key, row["metric"].removesuffix("_mean"))].append(row)
    endpoint_rows = []
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        for key, values in sorted(groups.items(), key=lambda item: str(item[0])):
            fig, ax = plt.subplots(figsize=(7, 4))
            series = defaultdict(list)
            for row in values:
                series[_label(row)].append(row)
            for index, (label, points) in enumerate(sorted(series.items())):
                points.sort(key=lambda row: row["budget"] or 0)
                x = [row["budget"] for row in points]
                y = [row["value"] for row in points]
                error = [
                    deviations.get(
                        (
                            row["report"],
                            row["aggregation"],
                            row["budget"],
                            row["metric"].removesuffix("_mean") + "_std",
                        ),
                        0,
                    )
                    for row in points
                ]
                if x[0] is None:
                    ax.barh(index, y[0], xerr=error[0], capsize=3)
                else:
                    ax.errorbar(
                        x,
                        y,
                        yerr=error,
                        label=label,
                        marker="o",
                        markersize=3,
                        linestyle="--" if points[0]["input_form"] == "r" else "-",
                        capsize=2,
                        linewidth=1.2,
                    )
                for row in points if x[0] is None else [points[0], points[-1]]:
                    if row not in endpoint_rows:
                        endpoint_rows.append(row)
            if values[0]["budget"] is None:
                ax.set_yticks(range(len(series)), sorted(series))
                ax.set_xlabel(_display(key[-1]))
            else:
                ax.set_xscale("log")
                budgets = sorted({row["budget"] for row in values})
                ax.set_xticks(budgets, [str(b) for b in budgets])
                ax.set_xlabel("Query budget K")
                ax.set_ylabel(_display(key[-1]))
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1),
                    fontsize=7,
                    frameon=False,
                )
            ax.set_title(" / ".join(_display(part) for part in key[:-1] if part))
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
            path = output_dir / (_filename(key) + ".pdf")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            files.append(path)
    endpoints = output_dir / "endpoints.csv"
    if endpoint_rows:
        with endpoints.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(endpoint_rows[0]))
            writer.writeheader()
            writer.writerows(endpoint_rows)
        files.append(endpoints)
    diagnostic_files, diagnostic_sources = render_diagnostics(root, output_dir)
    files.extend(diagnostic_files)
    if capabilities is not None:
        files.extend(render_capabilities(rows, capabilities, output_dir))
    if not files:
        raise ValueError("no complete run or diagnostic metrics found")
    manifest = {
        "schema_version": 1,
        "source_reports": sorted(
            {row["report"] for row in rows} | set(diagnostic_sources)
        ),
        "files": [
            {
                "path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in files
        ],
        "complete": True,
    }
    atomic_json(output_dir / "render_manifest.json", manifest)
    return manifest
