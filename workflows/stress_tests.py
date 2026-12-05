#!/usr/bin/env python3
"""Reproduce the no-retraining response-length and Math tests."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import load_proxy

from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.experiments.stress import evaluate_external
from llm_api_provenance.features.io import save_features
from llm_api_provenance.framework.runners import MATH_FEATURES
from llm_api_provenance.inputs import add_input_form_argument
from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader
from llm_api_provenance.paths import run_directory


def _extract(
    records,
    proxy: dict,
    output: Path,
    *,
    device: str,
    response_tokens: int | None,
    early_exit: bool,
) -> None:
    reader = ProxyReader(
        ProxyConfig(
            model_name_or_path=proxy["model"],
            layer=int(proxy["layer"]),
            input_form=proxy["input_form"],
            max_length=int(proxy["max_length"]),
            batch_size=int(proxy["batch_size"]),
            device=device,
            dtype=proxy["dtype"],
            attention=proxy["attention"],
            early_exit=early_exit,
            max_response_tokens=response_tokens,
        )
    )
    try:
        save_features(output, reader.extract(records))
    finally:
        reader.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--proxy-tag", required=True)
    parser.add_argument(
        "--condition",
        choices=("length32", "length64", "length128", "math", "all"),
        default="all",
    )
    parser.add_argument(
        "--stage", choices=("extract", "evaluate", "all"), default="all"
    )
    parser.add_argument("--variant", default="100-way")
    parser.add_argument(
        "--split",
        choices=("train_test", "cross_validation"),
        default="train_test",
        help="evaluation split of the enrollment run whose probes are reused",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--proxy-config", type=Path, default=Path("configs/proxies.yaml")
    )
    parser.add_argument(
        "--enrollment-root",
        type=Path,
        default=Path("private/outputs"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("private/outputs/stress")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--early-exit", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()

    release = DatasetRelease(args.data_root)
    proxy = load_proxy(args.proxy_config, args.proxy_tag, args.input_form)
    if args.early_exit is None:
        args.early_exit = proxy["early_exit"]
    run_dir = run_directory(
        args.enrollment_root,
        dataset="agent",
        variant=args.variant,
        task="closed_set_multiclass",
        mode="dynamic",
        method="reader",
        name=args.proxy_tag,
        input_form=args.input_form,
    )
    enrollment = (
        run_dir / "cross_validation" if args.split == "cross_validation" else run_dir
    )
    probes_dir = enrollment / "artifacts" / "probes"
    selected = (
        ("length32", "agent", 32, "prompt_matched_out_of_fold"),
        ("length64", "agent", 64, "prompt_matched_out_of_fold"),
        ("length128", "agent", 128, "prompt_matched_out_of_fold"),
        ("math", "math", None, "fold_model_ensemble"),
    )
    for name, benchmark, token_limit, protocol in selected:
        if args.condition not in {name, "all"}:
            continue
        feature_root = (
            args.output_root / args.variant / args.proxy_tag / args.input_form / name
        )
        # The Math condition is the READER case of `provenance math`; both use
        # the fingerprints kept in the enrollment run, whoever extracts first.
        shared = name == "math"
        feature_path = (
            run_dir / MATH_FEATURES if shared else feature_root / "features.npz"
        )
        run_root = (
            feature_root / "cross_validation"
            if args.split == "cross_validation"
            else feature_root
        )
        if args.stage in {"extract", "all"} and not (shared and feature_path.exists()):
            records = release.records(args.variant, benchmark)
            _extract(
                records,
                proxy,
                feature_path,
                device=args.device,
                response_tokens=token_limit,
                early_exit=args.early_exit,
            )
        if args.stage in {"evaluate", "all"}:
            evaluate_external(
                feature_path,
                probes_dir,
                run_root / "report.json",
                protocol=protocol,
                input_form=args.input_form,
                budgets=(1, 5, 10, 20, 50, 100),
                grouping_seeds=(42, 43, 44),
            )


if __name__ == "__main__":
    main()
