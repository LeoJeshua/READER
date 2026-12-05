from __future__ import annotations

import argparse
from pathlib import Path

from llm_api_provenance.data.records import load_records
from llm_api_provenance.features.io import save_features
from llm_api_provenance.inputs import add_input_form_argument
from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader
from llm_api_provenance.paths import form_file


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--proxy", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_input_form_argument(parser)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attention", default="auto")
    parser.add_argument("--early-exit", action="store_true")
    parser.add_argument("--max-response-tokens", type=int)
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)
    records = load_records(args.records, allow_empty=args.allow_empty)
    reader = ProxyReader(
        ProxyConfig(
            model_name_or_path=args.proxy,
            layer=args.layer,
            input_form=args.input_form,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=args.device,
            dtype=args.dtype,
            attention=args.attention,
            early_exit=args.early_exit,
            max_response_tokens=args.max_response_tokens,
        )
    )
    try:
        features = reader.extract(records)
    finally:
        reader.close()
    save_features(form_file(args.output, args.input_form), features)


if __name__ == "__main__":
    main()
