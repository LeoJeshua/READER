"""Run, validate and report LLM provenance experiments."""

import argparse
import importlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from llm_api_provenance.framework.config import load_config, load_run
from llm_api_provenance.methods.registry import builtin_registry

COMMAND_MODULES = {
    "data": "data.cli",
    "extract": "experiments.extract",
    "embed": "methods.dna_dynamic",
    "closed-set": "tasks.closed_set",
    "relationship": "experiments.bench_a",
    "dna-static": "methods.dna_static",
    "deberta": "methods.deberta",
    "llmmap": "methods.llmmap_cli",
    "stress": "experiments.stress",
    "temporal": "experiments.temporal",
    "layers": "experiments.layers",
    "geometry": "experiments.geometry",
    "confusion": "reporting.confusion",
    "statistics": "reporting.statistics",
    "report": "reporting.runs",
    "paper-report": "reporting.cli",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in COMMAND_MODULES:
        module = importlib.import_module(
            "llm_api_provenance." + COMMAND_MODULES[argv[0]]
        )
        module.main(argv[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("methods", help="list registered method capabilities")
    listing.add_argument("--plugin", action="append", default=[])
    for command in ("validate", "run", "math", "open-set"):
        child = commands.add_parser(
            command,
            help={
                "math": "score Math with the models of a finished closed-set run",
                "open-set": "unknown-source rejection for a closed-set run preset",
            }.get(command),
        )
        source = child.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "--config", type=Path, nargs="+", help="one or more run YAML files"
        )
        if command == "run":
            source.add_argument(
                "--run-dir", type=Path, help="evaluate a saved experiment"
            )
            child.add_argument("--stage", choices=("all", "extract", "evaluate"))
        if command == "open-set":
            child.add_argument("--scores", nargs="+", help="known-likeness scores")
            child.add_argument("--threshold-rules", nargs="+")
            child.add_argument("--decision-modes", nargs="+")
        child.add_argument("--device", help="override the execution device")
        child.add_argument(
            "--input-form",
            choices=("ur", "r"),
            help="override input_form of the run files (they default to ur)",
        )
        child.add_argument(
            "--split",
            choices=("train_test", "cross_validation"),
            help="override evaluation.split of closed-set runs "
            "(default: train_test; the paper reports cross_validation)",
        )
    for command in COMMAND_MODULES:
        commands.add_parser(
            command, add_help=False, help="use this subcommand with --help"
        )
    args = parser.parse_args(argv)
    registry = builtin_registry()
    if args.command == "methods":
        registry.load_plugins(tuple(args.plugin))
        print(
            json.dumps(
                {
                    name: [asdict(c) for c in registry.get(name).capabilities]
                    for name in registry.names()
                },
                indent=2,
            )
        )
        return
    resuming = getattr(args, "run_dir", None) is not None
    if resuming:
        if (
            args.input_form is not None
            or args.split is not None
            or args.stage not in {None, "evaluate"}
        ):
            parser.error(
                "--run-dir evaluates the saved input form; only --device may change"
            )
        configs = [load_run(args.run_dir, device=args.device)]
    else:
        configs = [load_config(path) for path in args.config]
        overrides = {
            key: getattr(args, key)
            for key in ("device", "input_form")
            if getattr(args, key) is not None
        }
        configs = [replace(config, **overrides) for config in configs]
        if args.split is not None:
            if any(c.task.type == "relationship_binary" for c in configs):
                parser.error("--split applies to closed-set runs only")
            configs = [
                replace(c, evaluation={**c.evaluation, "split": args.split})
                for c in configs
            ]
    registry.load_plugins(
        tuple(dict.fromkeys(p for config in configs for p in config.plugins))
    )
    # Validate the entire batch before the first model is loaded.
    for config in configs:
        config.validate_method(registry)
    for config in configs:
        if args.command == "open-set":
            from llm_api_provenance.framework.runners import execute_open_set

            execute_open_set(
                config,
                scores=args.scores,
                threshold_rules=args.threshold_rules,
                decision_modes=args.decision_modes,
            )
            print(config.output_dir / "open_set" / "report.json")
        elif args.command == "math":
            from llm_api_provenance.framework.runners import execute_math

            execute_math(config)
            print(config.output_dir / "math" / "report.json")
        elif args.command == "validate":
            print(
                json.dumps(
                    {
                        "config": asdict(config),
                        "output_dir": str(config.output_dir),
                        "cache_dir": str(config.cache_dir),
                    },
                    indent=2,
                    default=str,
                )
            )
        else:
            from llm_api_provenance.framework.runners import execute

            stage = args.stage or ("evaluate" if resuming else "all")
            execute(config, registry, stage=stage)
            print(
                config.output_dir
                / ("extraction.json" if stage == "extract" else "report.json")
            )


if __name__ == "__main__":
    main()
