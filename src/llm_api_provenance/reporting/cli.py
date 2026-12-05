"""Generate paper figures and CSV tables directly from configured runs."""

import argparse
from pathlib import Path

from llm_api_provenance.reporting.figures import render_all


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("private/outputs"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("private/outputs/paper")
    )
    parser.add_argument(
        "--capabilities", type=Path, help="optional capability score YAML"
    )
    parser.add_argument(
        "--split",
        choices=("train_test", "cross_validation"),
        help="required when the root holds closed-set runs of both splits",
    )
    args = parser.parse_args(argv)
    render_all(
        args.root, args.output_dir, capabilities=args.capabilities, split=args.split
    )


if __name__ == "__main__":
    main()
