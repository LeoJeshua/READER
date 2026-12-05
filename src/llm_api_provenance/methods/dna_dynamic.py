from __future__ import annotations

import argparse
import gc
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from llm_api_provenance.data.records import ResponseRecord, load_records
from llm_api_provenance.features.io import FeatureBatch, save_features
from llm_api_provenance.inputs import (
    add_input_form_argument,
    format_input,
    normalize_input_form,
)
from llm_api_provenance.paths import form_file


@dataclass(frozen=True, slots=True)
class SentenceEncoderConfig:
    model_name_or_path: str
    input_form: str
    batch_size: int = 32
    device: str = "cuda"
    max_length: int | None = None
    normalize: bool = False

    def __post_init__(self):
        normalize_input_form(self.input_form)


class SentenceEmbeddingReader:
    def __init__(self, config: SentenceEncoderConfig):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "install llm-api-provenance[encoders] for sentence encoders"
            ) from error
        self.config = config
        self.encoder = SentenceTransformer(
            config.model_name_or_path,
            device=config.device,
        )
        if config.max_length is not None:
            self.encoder.max_seq_length = config.max_length

    def close(self) -> None:
        del self.encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extract(self, records: list[ResponseRecord]) -> FeatureBatch:
        if not records:
            raise ValueError("records must be non-empty")
        texts = [
            format_input(row.prompt, row.response, self.config.input_form)
            for row in records
        ]
        features = self.encoder.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize,
        ).astype(np.float32)
        return FeatureBatch(
            features=features,
            labels=[row.label for row in records],
            sample_ids=[row.sample_id for row in records],
            metadata={
                "schema_version": 1,
                "protocol": "response_sentence_embedding_v1",
                "config": asdict(self.config),
                "input_form": self.config.input_form,
            },
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, action="append", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-length", type=int)
    add_input_form_argument(parser)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)
    records = load_records(args.records, allow_empty=args.allow_empty)
    reader = SentenceEmbeddingReader(
        SentenceEncoderConfig(
            model_name_or_path=args.model,
            batch_size=args.batch_size,
            device=args.device,
            max_length=args.max_length,
            input_form=args.input_form,
            normalize=args.normalize,
        )
    )
    try:
        save_features(form_file(args.output, args.input_form), reader.extract(records))
    finally:
        reader.close()


if __name__ == "__main__":
    main()
