"""Access READER-Bench, READER-Bench-Shift and Bench-A-derived.

The three datasets are hosted on the Hugging Face Hub and mirrored under the
data root on first use.

READER-Bench holds the Agent and Math responses of 165 sources. 100 of them
are enrolled (``100-way``); the other 65 are unknown sources of the rejection
experiment.

READER-Bench-Shift holds 30 of the enrolled sources (``30-way``): their Agent
and Math responses and the deployment-shift test conditions.

Bench-A-derived holds the pairwise relationship task: the responses of its
models, the model pairs and the split protocols.

Every table is a Parquet file; the ``manifest.json`` of a dataset lists them
with their checksums.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from llm_api_provenance.data.records import ResponseRecord, read_rows

HUB_NAMESPACE = os.environ.get("READER_HF_NAMESPACE", "LeoJeshua")
READER_BENCH = "READER-Bench"
READER_BENCH_SHIFT = "READER-Bench-Shift"
BENCH_A = "Bench-A-derived"
HUB_DATASETS = (READER_BENCH, READER_BENCH_SHIFT, BENCH_A)
# Pin a dataset to its release tag once published; None follows the default branch.
HUB_REVISIONS: dict[str, str | None] = dict.fromkeys(HUB_DATASETS)
# Subsets every source answers: the enrollment prompts and the unseen domain.
BENCHMARKS = ("agent", "math")
# The candidate set of READER-Bench-Shift; every other one is in READER-Bench.
SHIFT_VARIANT = "30-way"
# Tables of the relationship task, by their manifest key.
BENCH_A_TABLES = (
    "prompt_panel",
    "main_pairs",
    "disjoint_pairs",
    "responses",
    "model_roster",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_sha256(rows: list[dict[str, Any]]) -> str:
    """Digest of rows as JSON lines; it does not depend on the file encoding."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    return digest.hexdigest()


def _check(path: Path, entry: dict[str, Any], *, full: bool) -> None:
    """One table against its manifest entry; ``full`` also decodes every row."""
    if _sha256(path) != entry["sha256"]:
        raise ValueError(f"checksum mismatch: {path}")
    if full:
        rows = read_rows(path)
        if len(rows) != entry["records"]:
            raise ValueError(f"record count mismatch: {path}")
        if rows_sha256(rows) != entry["rows_sha256"]:
            raise ValueError(f"row checksum mismatch: {path}")


class HubMirror:
    """A local mirror of one dataset repository: ``<root>/<name>``."""

    def __init__(self, root: str | Path, name: str, *, download: bool = True):
        self.name = name
        self.root = Path(root) / name
        if not (self.root / "manifest.json").is_file():
            if not download:
                raise FileNotFoundError(
                    f"{self.root} is missing; run `provenance data download`"
                )
            self.download(root, name)
        self.manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest.get("schema_version") != 2:
            raise ValueError(f"unsupported {name} manifest schema")

    @staticmethod
    def download(root: str | Path, name: str) -> Path:
        from huggingface_hub import snapshot_download

        target = Path(root) / name
        snapshot_download(
            repo_id=f"{HUB_NAMESPACE}/{name}",
            repo_type="dataset",
            revision=HUB_REVISIONS.get(name),
            local_dir=target,
        )
        return target


class HubDataset(HubMirror):
    """READER-Bench or READER-Bench-Shift: sources, candidate sets and subsets."""

    def models(self) -> list[dict[str, Any]]:
        return read_rows(self.root / self.manifest["models"]["path"])

    def labels(self, variant: str | None = None) -> list[str]:
        """All sources in roster order, or the sources of one candidate set."""
        if variant is None:
            return [row["label"] for row in self.models()]
        try:
            return list(self.manifest["variants"][variant])
        except KeyError as error:
            raise ValueError(
                f"unknown variant {variant!r}; "
                f"choose from {tuple(self.manifest['variants'])}"
            ) from error

    @property
    def test_sample_ids(self) -> list[str]:
        return list(self.manifest["split"]["test_sample_ids"])

    def splits(self, subset: str) -> tuple[str, ...]:
        try:
            return tuple(self.manifest["configs"][subset])
        except KeyError as error:
            raise ValueError(
                f"unknown {self.name} subset {subset!r}; "
                f"choose from {tuple(self.manifest['configs'])}"
            ) from error

    def path(self, subset: str, split: str) -> Path:
        if split not in self.splits(subset):
            raise ValueError(f"{self.name}/{subset} has no {split!r} split")
        return self.root / subset / f"{split}.parquet"

    def rows(
        self,
        subset: str,
        split: str | None = None,
        labels: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Rows of one subset ordered by ``labels``, then by file order."""
        selected = self.splits(subset) if split is None else (split,)
        order = {label: i for i, label in enumerate(labels or self.labels())}
        rows = [
            row
            for name in selected
            for row in read_rows(self.path(subset, name))
            if row["label"] in order
        ]
        rows.sort(key=lambda row: order[row["label"]])
        return rows

    def validate(self, *, full: bool = False) -> dict[str, Any]:
        files = records = 0
        entries = [
            (self.path(subset, split), entry)
            for subset, splits in self.manifest["configs"].items()
            for split, entry in splits.items()
        ]
        entries += [
            (self.root / entry["path"], entry)
            for entry in self.manifest.get("extra_files", {}).values()
        ]
        for path, entry in entries:
            _check(path, entry, full=full)
            files += 1
            records += int(entry["records"])
        models = self.manifest["models"]
        _check(self.root / models["path"], models, full=full)
        labels = self.labels()
        if len(labels) != self.manifest["sources"]:
            raise ValueError(f"{self.name} roster size differs from its manifest")
        for variant, members in self.manifest["variants"].items():
            if [label for label in labels if label in set(members)] != members:
                raise ValueError(f"{variant} is not an ordered subset of the roster")
        return {
            "sources": self.manifest["sources"],
            "files": files + 1,
            "records": records,
            "full_validation": full,
        }


class RelationshipDataset(HubMirror):
    """Bench-A-derived: responses, model pairs and their split protocols."""

    def table(self, key: str) -> Path:
        return self.root / self.manifest[key]["path"]

    def models(self) -> list[dict[str, Any]]:
        return read_rows(self.table("model_roster"))

    def split_path(self, protocol: str) -> Path:
        """Split definitions of one protocol, one row per split."""
        try:
            relative = self.manifest["splits"][protocol]["path"]
        except KeyError as error:
            choices = tuple(self.manifest["splits"])
            raise ValueError(
                f"unknown Bench-A split {protocol!r}; choose from {choices}"
            ) from error
        return self.root / relative

    def validate(self, *, full: bool = False) -> dict[str, Any]:
        entries = [self.manifest[key] for key in BENCH_A_TABLES]
        entries += self.manifest["splits"].values()
        for entry in entries:
            _check(self.root / entry["path"], entry, full=full)
        return {
            "models": self.manifest["models"],
            "files": len(entries),
            "records": self.manifest["records"],
            "full_validation": full,
        }


class DatasetRelease:
    """The datasets as seen by the experiments, rooted at the data directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._bench: HubDataset | None = None
        self._shift: HubDataset | None = None
        self._bench_a: RelationshipDataset | None = None

    @property
    def bench(self) -> HubDataset:
        """The mirrored READER-Bench, downloaded on first access."""
        if self._bench is None:
            self._bench = HubDataset(self.root, READER_BENCH)
        return self._bench

    @property
    def shift(self) -> HubDataset:
        """The mirrored READER-Bench-Shift, downloaded on first access."""
        if self._shift is None:
            self._shift = HubDataset(self.root, READER_BENCH_SHIFT)
        return self._shift

    @property
    def bench_a(self) -> RelationshipDataset:
        """The mirrored Bench-A-derived, downloaded on first access."""
        if self._bench_a is None:
            self._bench_a = RelationshipDataset(self.root, BENCH_A)
        return self._bench_a

    def dataset(self, variant: str) -> HubDataset:
        """The dataset that holds one candidate set."""
        return self.shift if variant == SHIFT_VARIANT else self.bench

    @property
    def variants(self) -> tuple[str, ...]:
        """The candidate sets of READER-Bench, then that of READER-Bench-Shift."""
        return (*self.bench.manifest["variants"], SHIFT_VARIANT)

    def labels(self, variant: str) -> list[str]:
        return self.dataset(variant).labels(variant)

    def roster(self, variant: str) -> list[dict[str, Any]]:
        """Model metadata of one candidate set, in roster order."""
        members = set(self.labels(variant))
        models = self.dataset(variant).models()
        return [row for row in models if row["label"] in members]

    def unknown_sources(self) -> dict[str, list[str]]:
        """Sources outside the enrolled set, used only for unknown rejection."""
        open_set = self.bench.manifest["open_set"]
        return {
            "calibration": list(open_set["unknown_calibration"]),
            "test": list(open_set["unknown_test"]),
        }

    def source_records(
        self,
        labels: list[str],
        benchmark: str,
        split: str | None = None,
        *,
        dataset: HubDataset | None = None,
    ) -> list[ResponseRecord]:
        """Responses of ``labels`` in that order, each in prompt-panel order.

        ``split=None`` returns the complete panel (train and test); the
        evaluation code separates the test prompts itself. The responses come
        from READER-Bench unless another ``dataset`` is given.
        """
        if benchmark not in BENCHMARKS:
            raise ValueError("benchmark must be agent or math")
        rows = (dataset or self.bench).rows(benchmark, split, labels)
        order = {label: i for i, label in enumerate(labels)}
        rows.sort(key=lambda row: (order[row["label"]], row["sample_id"]))
        return [ResponseRecord.from_dict(row) for row in rows]

    def records(
        self,
        variant: str,
        benchmark: str,
        split: str | None = None,
    ) -> list[ResponseRecord]:
        """Responses of one candidate set in roster order."""
        return self.source_records(
            self.labels(variant), benchmark, split, dataset=self.dataset(variant)
        )

    def iter_jsonl_bytes(
        self, variant: str, benchmark: str, split: str | None = None
    ) -> Iterator[bytes]:
        for record in self.records(variant, benchmark, split):
            yield (json.dumps(record.to_dict(), ensure_ascii=False) + "\n").encode()

    def bench_a_models(self) -> list[dict[str, Any]]:
        return self.bench_a.models()

    def bench_a_responses_path(self) -> Path:
        """All responses, in roster order and each model in prompt-panel order."""
        return self.bench_a.table("responses")

    def bench_a_pairs_path(self) -> Path:
        return self.bench_a.table("main_pairs")

    def bench_a_disjoint_pairs_path(self) -> Path:
        return self.bench_a.table("disjoint_pairs")

    def bench_a_split_path(self, protocol: str) -> Path:
        return self.bench_a.split_path(protocol)

    def validate(self, *, full: bool = False) -> dict[str, Any]:
        """Check every mirrored file of the datasets against their manifests."""
        return {
            dataset.name: dataset.validate(full=full)
            for dataset in (self.bench, self.shift, self.bench_a)
        }
