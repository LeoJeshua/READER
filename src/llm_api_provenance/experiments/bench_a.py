"""Bench-A-derived static relationship evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from llm_api_provenance.artifacts import atomic_json as _atomic_json
from llm_api_provenance.data.records import iter_records, read_rows, read_splits
from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.features.io import load_feature_metadata
from llm_api_provenance.inputs import (
    add_input_form_argument,
    metadata_input_form,
    require_input_form,
)
from llm_api_provenance.methods.mpt import similarity as mpt_similarity
from llm_api_provenance.methods.pairwise import vector_distances
from llm_api_provenance.methods.phylolm import similarity as phylolm_similarity
from llm_api_provenance.methods.reader_features import reader_pair_features
from llm_api_provenance.paths import form_file
from llm_api_provenance.tasks.relationship import evaluate_pair_features


def response_method_features(
    release: DatasetRelease,
    pairs: Sequence[dict[str, Any]],
) -> dict[str, np.ndarray]:
    path = release.bench_a_responses_path()
    by_model: dict[str, list] = {}
    for record in iter_records(path, allow_empty=True):
        by_model.setdefault(record.label, []).append(record)
    if not by_model:
        raise ValueError(f"empty Bench-A response table: {path}")
    responses = {
        label: [r.response for r in sorted(records, key=lambda r: r.sample_id)]
        for label, records in by_model.items()
    }
    mpt = []
    phylolm = []
    for pair in pairs:
        left = responses[str(pair["model_a"])]
        right = responses[str(pair["model_b"])]
        mpt.append(mpt_similarity(left, right))
        phylolm.append(phylolm_similarity(left, right))
    return {
        "mpt": np.asarray(mpt, dtype=np.float32)[:, None],
        "phylolm": np.asarray(phylolm, dtype=np.float32)[:, None],
    }


def evaluate(
    *,
    data_root: Path,
    split_protocol: str,
    output: Path,
    reader_features: Path | None = None,
    dna_vectors: Mapping[str, Path] | None = None,
    input_form: str | None = None,
) -> dict[str, Any]:
    release = DatasetRelease(data_root)
    if split_protocol == "pair_disjoint":
        pairs_path = release.bench_a_pairs_path()
    else:
        pairs_path = release.bench_a_disjoint_pairs_path()
    pairs = read_rows(pairs_path)
    splits_path = release.bench_a_split_path(split_protocol)
    splits = read_splits(splits_path)
    pair_features = response_method_features(release, pairs)
    method_forms = {"mpt": "r", "phylolm": "r"}
    if reader_features is not None:
        metadata = load_feature_metadata(reader_features)
        if input_form is not None:
            require_input_form(metadata, input_form)
        method_forms.update(
            {
                f"reader_{name}": metadata_input_form(metadata)
                for name in ("dc", "ac", "dc-ac")
            }
        )
        pair_features.update(
            {
                f"reader_{name}": value
                for name, value in reader_pair_features(
                    reader_features,
                    pairs,
                ).items()
            }
        )
    for tag, path in (dna_vectors or {}).items():
        with np.load(path, allow_pickle=True) as archive:
            metadata = (
                json.loads(str(archive["metadata"].item()))
                if "metadata" in archive
                else {}
            )
            if input_form is not None:
                require_input_form(metadata, input_form)
            method_forms[f"dna_{tag}"] = metadata_input_form(metadata)
            names = [str(value) for value in archive["model_names"].tolist()]
            vectors = {
                name: vector
                for name, vector in zip(names, archive["vectors"], strict=True)
            }
        pair_features[f"dna_{tag}"] = vector_distances(pairs, vectors)[:, None]
    report = {
        "schema_version": 1,
        "protocol": "reader_bench_a_relationship_v1",
        "split_protocol": split_protocol,
        "pairs": len(pairs),
        "splits": len(splits["splits"]),
        "method_input_forms": method_forms,
        "methods": evaluate_pair_features(pairs, splits, pair_features),
        "complete": True,
    }
    _atomic_json(output, report)
    return report


def _name_path(value: str) -> tuple[str, Path]:
    try:
        name, path = value.split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected NAME=PATH") from error
    return name, Path(path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--split-protocol",
        choices=("pair_disjoint", "model_disjoint", "family_disjoint"),
        required=True,
    )
    parser.add_argument("--reader-features", type=Path)
    parser.add_argument("--dna-vectors", type=_name_path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    evaluate(
        data_root=args.data_root,
        split_protocol=args.split_protocol,
        output=form_file(args.output, args.input_form),
        input_form=args.input_form,
        reader_features=args.reader_features,
        dna_vectors=dict(args.dna_vectors),
    )


if __name__ == "__main__":
    main()
