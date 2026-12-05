#!/usr/bin/env python3
"""Run all relationship splits and READER components from shared presets."""

import argparse
from dataclasses import replace
from pathlib import Path

from llm_api_provenance.framework.config import load_config, load_run
from llm_api_provenance.framework.runners import execute
from llm_api_provenance.methods.registry import builtin_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--stage", choices=("extract", "evaluate", "all"), default="all"
    )
    parser.add_argument("--device")
    args = parser.parse_args()
    registry = builtin_registry()
    configs = [load_config(path) for path in args.config]
    for config in configs:
        config.validate_method(registry)
        if config.task.type != "relationship_binary":
            parser.error("Bench-A workflow requires relationship run presets")
        if args.stage != "all" and config.method != "reader":
            parser.error("extract/evaluate stages require READER presets")
    for base in configs:
        base = replace(base, device=args.device or base.device)
        cached = base.method_options.get("features")
        if base.method == "reader" and not cached:
            if args.stage == "evaluate":
                base = load_run(base.output_dir, device=args.device)
            else:
                execute(base, registry, stage="extract")
            if args.stage == "extract":
                continue
        if base.method == "reader" and cached and args.stage == "extract":
            parser.error("a cached-feature preset cannot extract again")
        if base.method == "dna_static":
            execute(base, registry)
        for protocol in ("pair_disjoint", "model_disjoint", "family_disjoint"):
            if base.method == "dna_static" and protocol == base.evaluation.get(
                "split_protocol", "pair_disjoint"
            ):
                continue
            components = ("dc", "ac", "dc-ac") if base.method == "reader" else (None,)
            for component in components:
                if protocol == base.evaluation.get(
                    "split_protocol", "pair_disjoint"
                ) and component == base.method_options.get(
                    "component", "dc-ac" if base.method == "reader" else None
                ):
                    execute(base, registry, stage="evaluate" if component else "all")
                    continue
                options = dict(base.method_options)
                if base.method == "dna_static":
                    options = {
                        "vectors": base.method_options.get("vectors")
                        or str(base.output_dir / "vectors.npz")
                    }
                if component:
                    options = {
                        "features": cached or str(base.output_dir / "features.npz"),
                        "component": component,
                    }
                config = replace(
                    base,
                    name=base.name
                    + "--"
                    + protocol
                    + ("--" + component if component else ""),
                    method_options=options,
                    evaluation={**base.evaluation, "split_protocol": protocol},
                )
                execute(config, registry)


if __name__ == "__main__":
    main()
