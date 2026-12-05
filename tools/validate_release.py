#!/usr/bin/env python3
"""Validate the public release as an isolated, checksum-stable artifact."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from llm_api_provenance.data.release import SHIFT_VARIANT, DatasetRelease

FORBIDDEN_TEXT = re.compile(
    r"/data/"
    r"projects/|/mnt/"
    r"shared-storage|"
    r"(?:sk-[A-Za-z0-9]{16,})|(?:hf_[A-Za-z0-9]{16,})|"
    r"(?:api[_-]?key\s*[:=]\s*[\"']?"
    r"(?!EMPTY\b|NONE\b|PLACEHOLDER\b)[A-Za-z0-9_-]{20,})|"
    r"(?:https?://(?:35|100)\.)",
    re.IGNORECASE,
)
TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".sh",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
LOCAL_ONLY_PREFIXES = (
    ("private",),
    ("cache",),
    ("outputs",),
    ("artifacts",),
    (".venv",),
    ("benchmarks", "mmlu_pro", "results"),
    ("data", "READER-Bench"),
    ("data", "READER-Bench-Shift"),
    ("data", "Bench-A-derived"),
    ("data", "mmlu_pro"),
    ("visualization", "node_modules"),
    ("visualization", "dist"),
    ("visualization", ".vite"),
    ("visualization", "playwright-report"),
    ("visualization", "test-results"),
)


def validate_benchmark(root: Path, *, full: bool) -> dict:
    """Check the mirrored datasets and the candidate sets used by the code."""
    release = DatasetRelease(root / "data")
    report = release.validate(full=full)
    models = release.bench.models()
    enrolled = [row["label"] for row in models if row["enrolled"]]
    if enrolled != release.labels("100-way"):
        raise ValueError("READER-Bench enrolled sources differ from 100-way")
    shift = release.shift.labels()
    if shift != release.labels(SHIFT_VARIANT):
        raise ValueError(f"READER-Bench-Shift sources differ from {SHIFT_VARIANT}")
    if shift != [label for label in enrolled if label in set(shift)]:
        raise ValueError("shift sources must be enrolled sources, in roster order")
    if release.shift.test_sample_ids != release.bench.test_sample_ids:
        raise ValueError("the two datasets must hold out the same Agent prompts")
    for subset in release.shift.manifest["configs"]:
        for split in release.shift.splits(subset):
            covered = {row["label"] for row in release.shift.rows(subset, split)}
            if covered != set(shift):
                raise ValueError(f"{subset}/{split} must cover every shift source")
    unknown = release.unknown_sources()
    outside = {row["label"] for row in models if not row["enrolled"]}
    if set(unknown["calibration"]) | set(unknown["test"]) != outside or (
        set(unknown["calibration"]) & set(unknown["test"])
    ):
        raise ValueError("unknown sources must partition the non-enrolled sources")
    report["candidate_sets"] = {
        variant: len(release.labels(variant)) for variant in release.variants
    }
    report["unknown_sources"] = {name: len(rows) for name, rows in unknown.items()}
    return report


def validate_release_boundary(root: Path) -> dict[str, int]:
    scanned = 0
    symlinks = []
    violations = []
    ignored_parts = {".git", ".pytest_cache", ".ruff_cache", "__pycache__"}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(
            relative.parts[: len(prefix)] == prefix
            for prefix in LOCAL_ONLY_PREFIXES
        ):
            continue
        if any(part in ignored_parts for part in relative.parts):
            continue
        if path.is_symlink():
            symlinks.append(relative.as_posix())
            continue
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        scanned += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        match = FORBIDDEN_TEXT.search(text)
        if match:
            violations.append(f"{relative}:{match.group(0)}")
    if symlinks:
        raise ValueError(f"public release contains symlinks: {symlinks[:5]}")
    if violations:
        raise ValueError(f"public release boundary violations: {violations[:5]}")
    return {"text_files_scanned": scanned, "symlinks": 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument(
        "--boundary-only",
        action="store_true",
        help="skip the datasets mirrored from the Hugging Face Hub",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    report = {
        "schema_version": 3,
        "boundary": validate_release_boundary(root),
        "complete": True,
    }
    if not args.boundary_only:
        report["data"] = validate_benchmark(root, full=args.full_data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
