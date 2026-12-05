from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from llm_api_provenance.data.release import (
    BENCHMARKS,
    HUB_DATASETS,
    HUB_NAMESPACE,
    DatasetRelease,
    HubMirror,
)


def _materialize(
    release: DatasetRelease,
    *,
    variant: str,
    benchmark: str,
    split: str | None,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = release.iter_jsonl_bytes(variant, benchmark, split)
    if output.suffix == ".gz":
        with output.open("wb") as raw_handle:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw_handle, mtime=0
            ) as handle:
                for line in lines:
                    handle.write(line)
        return
    with output.open("wb") as handle:
        for line in lines:
            handle.write(line)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "download",
        help=f"mirror {', '.join(HUB_DATASETS)} of {HUB_NAMESPACE} from the Hub",
    )
    validate = subparsers.add_parser("validate")
    validate.add_argument("--full", action="store_true")
    materialize = subparsers.add_parser("materialize")
    materialize.add_argument("--variant", required=True)
    materialize.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    materialize.add_argument("--split", choices=("train", "test"))
    materialize.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "download":
        for name in HUB_DATASETS:
            print(HubMirror.download(args.data_root, name))
        return
    release = DatasetRelease(args.data_root)
    if args.command == "validate":
        print(json.dumps(release.validate(full=args.full), indent=2))
    else:
        _materialize(
            release,
            variant=args.variant,
            benchmark=args.benchmark,
            split=args.split,
            output=args.output,
        )


if __name__ == "__main__":
    main()
