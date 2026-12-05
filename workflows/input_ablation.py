#!/usr/bin/env python3
"""Run one READER preset under both input forms (UR and R)."""

import argparse
from dataclasses import replace
from pathlib import Path

from llm_api_provenance.framework.config import load_config, load_run
from llm_api_provenance.framework.runners import execute
from llm_api_provenance.methods.registry import builtin_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--input-forms", nargs="+", choices=("ur", "r"), default=["ur", "r"]
    )
    parser.add_argument(
        "--stage", choices=("extract", "evaluate", "all"), default="all"
    )
    parser.add_argument("--device")
    args = parser.parse_args()
    base = load_config(args.config)
    if base.method != "reader" or base.task.type != "closed_set_multiclass":
        parser.error("input comparison requires a READER closed-set run preset")
    registry = builtin_registry()
    for form in dict.fromkeys(args.input_forms):
        config = replace(base, input_form=form, device=args.device or base.device)
        if args.stage == "evaluate":
            config = load_run(config.output_dir, device=args.device)
        execute(config, registry, stage=args.stage)


if __name__ == "__main__":
    main()
