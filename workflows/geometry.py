#!/usr/bin/env python3
"""Rebuild the source-signature geometry on Agent prompts from form-specific caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.experiments.geometry import analyze_agent
from llm_api_provenance.features.io import load_feature_metadata
from llm_api_provenance.inputs import add_input_form_argument, require_input_form
from llm_api_provenance.paths import run_directory

PAPER_CANDIDATE_PAIRS = (
    ("ds_distill_qwen_32b", "qwq_32b"),
    ("minimax_m3", "claude_sonnet46"),
    ("claude_sonnet4", "deepseek_v4_pro"),
    ("gemma4_31b", "gemini31_flash_lite"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--variant", default="100-way")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--role", choices=("main", "full"), default="full")
    parser.add_argument(
        "--proxy-config", type=Path, default=Path("configs/proxies.yaml")
    )
    parser.add_argument("--feature-root", type=Path, default=Path("private/outputs"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("private/outputs/geometry")
    )
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()

    config = yaml.safe_load(args.proxy_config.read_text(encoding="utf-8"))
    models = [row for row in config["models"] if args.role in row.get("roles", [])]
    features = {
        str(row["tag"]): run_directory(
            args.feature_root,
            dataset="agent",
            variant=args.variant,
            task="closed_set_multiclass",
            mode="dynamic",
            method="reader",
            name=str(row["tag"]),
            input_form=args.input_form,
        )
        / "features.npz"
        for row in models
    }
    for path in features.values():
        require_input_form(load_feature_metadata(path), args.input_form)
    output_dir = args.output_dir / args.variant / args.role / args.input_form
    output_dir.mkdir(parents=True, exist_ok=True)
    # Source families come from the benchmark's model table.
    roster_path = output_dir / "roster.json"
    roster_path.write_text(
        json.dumps(DatasetRelease(args.data_root).roster(args.variant), indent=2),
        encoding="utf-8",
    )
    analyze_agent(
        features=features,
        roster_path=roster_path,
        proxy_config=args.proxy_config,
        output_dir=output_dir,
        display_proxy="qwen35_9b",
        candidate_pairs=list(PAPER_CANDIDATE_PAIRS),
        min_family_size=5,
        prompt_splits=5,
        permutations=args.permutations,
        bootstrap_samples=args.bootstrap_samples,
        seed=42,
    )


if __name__ == "__main__":
    main()
