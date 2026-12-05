#!/usr/bin/env python3
"""Run strictly matched temporal representations for one proxy reader."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import load_proxy

from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.experiments.temporal import evaluate
from llm_api_provenance.features.io import save_features
from llm_api_provenance.inputs import add_input_form_argument
from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader


def main() -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--proxy-tag", required=True)
    parser.add_argument(
        "--stage", choices=("extract", "evaluate", "all"), default="all"
    )
    parser.add_argument("--variant", default="100-way")
    parser.add_argument(
        "--split",
        choices=("train_test", "cross_validation"),
        default="train_test",
        help="score on the test split (default) or on all five folds",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--proxy-config", type=Path, default=Path("configs/proxies.yaml")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("private/outputs/temporal-controls")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--early-exit", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()

    proxy = load_proxy(args.proxy_config, args.proxy_tag, args.input_form)
    if args.early_exit is None:
        args.early_exit = proxy["early_exit"]
    run_root = args.output_root / args.variant / args.proxy_tag / args.input_form
    dct_path = run_root / "dct-q8.npz"
    pooling_path = run_root / "max-last.npz"
    if args.stage in {"extract", "all"}:
        release = DatasetRelease(args.data_root)
        records = release.records(args.variant, "agent")
        reader = ProxyReader(
            ProxyConfig(
                model_name_or_path=proxy["model"],
                layer=int(proxy["layer"]),
                input_form=proxy["input_form"],
                max_length=int(proxy["max_length"]),
                batch_size=int(proxy["batch_size"]),
                device=args.device,
                dtype=proxy["dtype"],
                attention=proxy["attention"],
                early_exit=args.early_exit,
            )
        )
        try:
            dct, pooling = reader.extract_temporal_controls(records, n_modes=8)
            save_features(dct_path, dct)
            save_features(pooling_path, pooling)
        finally:
            reader.close()
    if args.stage in {"evaluate", "all"}:
        if args.split == "cross_validation":
            run_root /= "cross_validation"
        evaluate(
            dct_path=dct_path,
            input_form=args.input_form,
            pooling_path=pooling_path,
            output=run_root / "report.json",
            predictions=run_root / "predictions.npz",
            device=args.device,
            budgets=(1, 5, 10, 20, 50, 100),
            grouping_seeds=(42, 43, 44),
            n_splits=5,
            split_seed=42,
            split=args.split,
        )


if __name__ == "__main__":
    main()
