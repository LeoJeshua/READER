# Data

This repository contains no data. All prompts and responses come from three
datasets on the Hugging Face Hub:
[READER-Bench](https://huggingface.co/datasets/LeoJeshua/READER-Bench),
[READER-Bench-Shift](https://huggingface.co/datasets/LeoJeshua/READER-Bench-Shift)
and [Bench-A-derived](https://huggingface.co/datasets/LeoJeshua/Bench-A-derived).
Their dataset pages describe the sources, subsets, fields and collection
settings.

## Mirror

`provenance data download` mirrors them into `data/READER-Bench/`,
`data/READER-Bench-Shift/` and `data/Bench-A-derived/`, which Git ignores.
`provenance run` mirrors the dataset it needs on first use. Every table of the
datasets is a Parquet file.

```bash
provenance data download
```

Validate every checksum, row and count of the mirrors against their
`manifest.json`:

```bash
provenance data --data-root data validate --full
```

Materialize one JSONL stream only when an external baseline needs a single
file:

```bash
provenance data --data-root data materialize \
  --variant 100-way --benchmark agent --split train \
  --output private/outputs/agent-100-way-train.jsonl.gz
```

## MMLU-Pro

MMLU-Pro is not redistributed. To run `benchmarks/mmlu_pro`, save the
`validation` and `test` splits of the official `TIGER-Lab/MMLU-Pro` release as
JSON lists in `data/mmlu_pro/validation.json` and `data/mmlu_pro/test.json`.
