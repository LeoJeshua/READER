"""Dataset adapters; custom JSONL or Parquet datasets need no benchmark code."""

from llm_api_provenance.data.records import load_records
from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.framework.config import DatasetConfig


def load_responses(config: DatasetConfig, *, allow_empty: bool = False):
    if config.responses:
        return load_records(list(config.responses), allow_empty=allow_empty)
    release = DatasetRelease(config.root)
    if config.name == "bench-a-derived":
        path = release.bench_a_responses_path()
        return load_records([path], allow_empty=allow_empty)
    if config.name in {"agent", "math"}:
        if config.variant is None:
            raise ValueError(f"{config.name} requires dataset.variant")
        return release.records(config.variant, config.name)
    raise ValueError(f"custom dataset {config.name!r} requires dataset.responses")


def relationship_paths(config: DatasetConfig, protocol: str):
    if config.pairs is not None and config.splits is not None:
        return config.pairs, config.splits
    if config.pairs is not None or config.splits is not None:
        raise ValueError("dataset.pairs and dataset.splits must be supplied together")
    if config.name != "bench-a-derived":
        raise ValueError("custom relationship datasets require pairs and splits")
    release = DatasetRelease(config.root)
    pairs = (
        release.bench_a_pairs_path()
        if protocol == "pair_disjoint"
        else release.bench_a_disjoint_pairs_path()
    )
    return pairs, release.bench_a_split_path(protocol)
