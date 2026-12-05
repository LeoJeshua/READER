#!/usr/bin/env python3
"""Extract every proxy layer of the Agent panel, select one and scan all."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import load_proxy

from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.experiments.layers import (
    evaluate_layer_scan,
    extract_layerwise,
    select_layer,
)
from llm_api_provenance.inputs import add_input_form_argument
from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader


def main() -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--proxy-tag", required=True)
    parser.add_argument(
        "--stage",
        choices=("extract", "select", "evaluate", "all"),
        default="all",
        help="select chooses the readout layer inside the training set; "
        "evaluate reports the held-out accuracy of every layer",
    )
    parser.add_argument("--variant", default="100-way")
    parser.add_argument(
        "--split",
        choices=("train_test", "cross_validation"),
        default="train_test",
        help="hold out the test split (default) or each of the five folds",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--proxy-config", type=Path, default=Path("configs/proxies.yaml")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("private/outputs/layer-scan")
    )
    parser.add_argument(
        "--cache-root", type=Path, default=Path("private/cache/layer-scan")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--retain-best-only", action="store_true")
    args = parser.parse_args()

    proxy = load_proxy(args.proxy_config, args.proxy_tag, args.input_form)
    run_root = args.output_root / args.variant / args.proxy_tag / args.input_form
    cache_dir = args.cache_root / args.variant / args.proxy_tag / args.input_form
    if args.stage in {"extract", "all"}:
        release = DatasetRelease(args.data_root)
        records = release.records(args.variant, "agent")
        reader = ProxyReader(
            ProxyConfig(
                model_name_or_path=proxy["model"],
                layer=0,
                input_form=proxy["input_form"],
                max_length=int(proxy["max_length"]),
                batch_size=int(proxy["batch_size"]),
                device=args.device,
                dtype=proxy["dtype"],
                attention=proxy["attention"],
            )
        )
        try:
            extract_layerwise(records, reader, cache_dir)
        finally:
            reader.close()
    if args.split == "cross_validation":
        run_root /= "cross_validation"
    if args.stage in {"select", "all"}:
        selection = select_layer(
            cache_dir,
            run_root / "selection.json",
            device=args.device,
            input_form=args.input_form,
            split=args.split,
        )
        print(f"{args.proxy_tag}: selected layers {selection['selected_layers']}")
    if args.stage in {"evaluate", "all"}:
        evaluate_layer_scan(
            cache_dir,
            run_root / "report.json",
            device=args.device,
            retain_best_only=args.retain_best_only,
            input_form=args.input_form,
            split=args.split,
        )


if __name__ == "__main__":
    main()
