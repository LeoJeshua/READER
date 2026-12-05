# READER 🔍

**Dynamic LLM Provenance from Query-Varying Interactions**

[English](README.md) | [简体中文](README_zh-CN.md)

[🏠 Project page](https://leojeshua.github.io/READER/) · [📄 Preprint](https://arxiv.org/abs/2606.10794) · [🌐 Model Provenance Atlas](https://leojeshua.github.io/READER-Atlas/) · [🧪 Reproduction guide](configs/paper/README.md)

READER identifies which enrolled language model produced a black-box response when prompts vary across interactions. A frozen proxy LLM reads the user query and response (UR), or the response alone (R), converts its response-token activation trajectory into a compact frequency-domain fingerprint, and produces source evidence through a lightweight linear probe. Bayesian evidence accumulation then combines multiple interactions across flexible query budgets.

## ✨ Highlights

- **Dynamic provenance.** Attribution operates on naturally varying queries instead of requiring a fixed diagnostic prompt set at inference time.
- **Temporal fingerprints.** Length-normalized DCT-II coefficients capture complementary DC and AC evidence over the complete response-token trajectory.
- **Lightweight enrollment.** The proxy remains frozen; only a linear source probe is trained for the enrolled ecosystem.
- **Budget-adaptive decisions.** Per-response source evidence is accumulated for any available query budget `K`.
- **Broader diagnostics.** The release includes no-retraining length and Math stress tests, static relationship analysis, layer scans, component ablations, and source-geometry visualizations.

## 🧠 Method at a Glance

1. **Read the interaction.** A frozen proxy processes the selected UR or R input, exposing hidden states at a selected layer.
2. **Extract a source fingerprint.** An orthonormal DCT-II summarizes the full response-token trajectory using its DC–AC representation.
3. **Decode response evidence.** A fold-local linear probe maps each fingerprint to evidence over candidate sources.
4. **Accumulate across queries.** Bayesian evidence accumulation combines response-level predictions as the query budget grows.

The canonical pipeline uses all response tokens and the full-rank DC–AC fingerprint. It does not require PCA, GRP, or SVD.

## 📦 Release

| Component | Scope |
|---|---|
| **READER-Bench** | A Parquet dataset on the [Hugging Face Hub](https://huggingface.co/datasets/LeoJeshua/READER-Bench): 99,000 Agent and Math responses of 165 sources |
| **READER-Bench-Shift** | A second Parquet dataset on the [Hugging Face Hub](https://huggingface.co/datasets/LeoJeshua/READER-Bench-Shift): 54,000 responses of 30 enrolled sources to the Agent and Math prompts and under deployment shift |
| **Splits** | `train` holds 400 Agent prompts per source; `test` holds the other 100 Agent prompts and every other test condition. No prompt appears in both |
| **Candidate sets** | `100-way`: the enrolled sources of READER-Bench. `30-way`: the sources of READER-Bench-Shift |
| **Unknown sources** | 65 further sources of READER-Bench, used only to test rejection of sources that were never enrolled |
| **Query budgets** | `K ∈ {1, 5, 10, 20, 50, 100}` |
| **Stress tests** | Controlled response length, no-retraining Math transfer, and deployment shift (domain, temperature, system prompt, multi-turn) |
| **Bench-A-derived** | A third Parquet dataset on the [Hugging Face Hub](https://huggingface.co/datasets/LeoJeshua/Bench-A-derived): pairwise relationship classification with pair-, model-, and family-disjoint protocols |
| **Cost profile** | Every run records its extraction time, fit time and parameter counts next to its accuracy |
| **Reporting** | Tools to generate reports, tables and figures from completed experiments |

The repository contains code only; all prompts and responses come from these three datasets. It also provides an official-style MMLU-Pro evaluator for OpenAI-compatible APIs, for which the MMLU-Pro questions must be obtained from their original release. Public files contain no credentials, private endpoints, model weights, cluster paths, or scheduler commands.

## 🚀 Quick Start

READER requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[plots,dev]'
```

Install the additional sentence-encoder dependencies used by DNA methods with:

```bash
pip install -e '.[encoders,plots,dev]'
```

Proxy feature extraction requires CUDA and access to the selected Hugging Face checkpoint. Once fingerprints have been extracted, evaluation supports either CPU or CUDA.

### Download and validate the data

```bash
provenance data download                 # mirrors the three datasets under data/
provenance data --data-root data validate --full
PYTHONPATH=src python tools/validate_release.py --full-data
pytest
```

`provenance run` also downloads the dataset it needs on first use. The validator checks every mirrored record against its checksum, the candidate sets, symlinks, and release boundaries.

## 🧪 Reproduce the Experiments

Start with the [matched-input reproduction guide](configs/paper/README.md).
Compare methods in separate **UR** and **R** panels using the same dataset,
source roster, splits and query budgets. The Agent task provides both forms for every
implemented method; Bench-A provides both for READER and DNA, with MPT and
PhyloLM included in the R panel. The guide lists all 42 executable presets.
UR is the input form of the paper and the default: a run file without
`input_form` and a `workflows/` script without `--input-form` read the user
query and the response.

### Dynamic provenance on Agent prompts

Run the canonical Qwen3.5-9B proxy on the 100-way task:

```bash
provenance run --config configs/runs/reader-agent-ur.yaml
provenance run --config configs/runs/reader-agent-r.yaml
```

By default the probe is fitted on the `train` split and scored on the `test` split. Outputs are written to `private/outputs/agent/100-way/closed_set_multiclass/dynamic/reader/qwen35_9b/ur/`, including the fingerprint archive, the fitted probe, test-set response evidence, and the query-budget report. Resume evaluation with `provenance run --run-dir RUN_DIRECTORY --device cpu`; this reuses the saved extraction configuration and fingerprints. Set `dataset.variant: 30-way` to enroll the sources of READER-Bench-Shift instead.

The `cost` section of every report gives the computational profile measured during that run: fingerprint extraction time per response and the parameters that actually ran, the number of trained parameters, the fit time, and the resulting per-response audit time. `provenance report` exports these values with the accuracy rows.

The paper reports five prompt-grouped folds over all 500 Agent prompts. The released `test` split is the first of those folds, so the same code reproduces that protocol:

```bash
provenance run --config configs/runs/reader-agent-ur.yaml --split cross_validation --stage evaluate
```

Cross-validation reports are kept in a `cross_validation/` subdirectory and reuse the fingerprints of the default run. Drop `--stage evaluate` when no fingerprints exist yet.

### Selecting the readout layer

```bash
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage extract
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage select
```

Each proxy is read at one layer, chosen inside the training set as in the paper. The `train` prompts keep their four folds. At every Transformer block a DC–AC probe is fitted on three folds and validated on the fourth, and the block with the highest mean validation accuracy is selected; the `test` split takes no part. The `layer` values in [`configs/methods/`](configs/methods/) are these choices for the `100-way` candidate set, so `provenance run` only computes the forward pass up to that layer. The selection is made once per input form (`--input-form ur` and `--input-form r`), and a preset stores both as `layer: {ur: ..., r: ...}`. For another proxy or candidate set, run the two commands and write the selected layer into the method preset. `--split cross_validation` reports the choice for the training set of every fold.

### Math: an unseen domain

```bash
provenance math --config configs/runs/reader-agent-ur.yaml
```

The command takes the same presets as `provenance run`, for READER, DNA, LLMmap and DeBERTa, and requires that run to be finished. It scores the Math responses of the enrolled sources with the saved probe or checkpoint; nothing is refitted. `--split cross_validation` scores with the five fold models of the paper protocol and reports their mean. The report is written to `math/report.json` inside the run directory, and `provenance report` lists its rows under the `math` dataset.

### No-retraining stress tests

```bash
python workflows/stress_tests.py --input-form ur \
  --proxy-tag qwen35_9b \
  --variant 100-way \
  --condition all \
  --stage all \
  --device cuda \
  --early-exit
```

Stress tests reuse the probes of the enrollment run above; pass `--split cross_validation` to reuse the five fold probes instead. Its `math` condition is the READER case of `provenance math`: both use the Math fingerprints stored in the run directory, so the panel is fingerprinted once.

### Deployment shift

```bash
python workflows/shift.py --input-form ur --proxy-tag qwen35_9b --device cuda
```

Probes for the `30-way` sources of READER-Bench-Shift are fitted on its `train` split only and then scored, without retraining, on held-out Agent prompts, Math, Medical and Physics questions, temperature 1.0, a neutral-style system prompt, and five-turn conversations. The report also covers the mixed-domain training sets, each with 400 responses per source.

### Rejecting unknown sources

```bash
provenance open-set --config configs/runs/reader-agent-ur.yaml
```

The command takes the same presets as `provenance run`, for READER, DNA, LLMmap and DeBERTa. The classifier is fitted on the enrolled sources, a rejection threshold is calibrated on held-out prompts with 25 unknown sources, and acceptance, rejection and attribution are reported on the test prompts with 40 other unknown sources. Enrolled-source fingerprints of an earlier run are reused. `--split cross_validation` rotates the test, calibration and training prompts over all five folds, as reported in the paper.

### Static relationship evaluation

```bash
python workflows/bench_a.py --config configs/paper/bench-a/*-ur.yaml configs/paper/bench-a/*-r.yaml
```

Readout layers are defined once in [`configs/methods/`](configs/methods/) and the proxy catalog references those presets; Bench-A-derived reads the layer selected on the Agent task for the same input form. Both evaluations use the same DC–AC fingerprint construction.

## 📈 Analyses and Paper Artifacts

```bash
python workflows/input_ablation.py --config configs/runs/reader-agent-ur.yaml
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage evaluate

MPLCONFIGDIR=private/cache/matplotlib provenance paper-report \
  --root private/outputs \
  --capabilities configs/capabilities.yaml \
  --output-dir private/outputs/paper
```

`provenance paper-report` regenerates the attribution, stress-test, component, layer, and capability figures together with machine-readable tables. Pass `--split` when the output root holds both train/test and cross-validation runs. The layer scan and the temporal controls also default to the train/test split and accept `--split cross_validation`. Dedicated commands expose out-of-fold confusion matrices (`provenance confusion`), source geometry (`provenance geometry`), and bootstrap, sign-flip, and Holm-corrected statistics (`provenance statistics`).

Executable presets and evaluation protocols are documented in [`configs/paper/README.md`](configs/paper/README.md). The plotting command reads completed run and diagnostic reports directly; select them with `--root`.

## 🗂️ Repository Structure

```text
configs/                  Model rosters and experiment definitions
data/                     Mirrors of the three datasets, created by `provenance data download`
src/llm_api_provenance/    Numerical core and experiment entry points
workflows/                End-to-end experiment orchestration
tests/                    Unit and integration tests
tools/                    Release validation utilities
benchmarks/mmlu_pro/       OpenAI-compatible MMLU-Pro evaluation
docs/                     Static project page
```

The independent [Model Provenance Atlas](https://leojeshua.github.io/READER-Atlas/) provides an interactive view of model-signature geometry across readers and attribution methods.

## 📄 Data and License

Code is released under the [MIT License](LICENSE). Prompt and response data are provided for research reproduction and remain subject to the applicable model and provider terms. [READER-Bench](https://huggingface.co/datasets/LeoJeshua/READER-Bench), [READER-Bench-Shift](https://huggingface.co/datasets/LeoJeshua/READER-Bench-Shift) and [Bench-A-derived](https://huggingface.co/datasets/LeoJeshua/Bench-A-derived) are distributed through the Hugging Face Hub and described on their dataset pages; [`data/README.md`](data/README.md) explains how to mirror and validate them.

## 📝 Citation

```bibtex
@misc{liu2026reader,
  title         = {READER: Dynamic LLM Provenance from Query-Varying Interactions},
  author        = {Liu, Jiaxu and Mu, Sunnan and Huang, Dong and Wang, Liuyin and Shao, Jing and Zhang, Jie},
  year          = {2026},
  eprint        = {2606.10794},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2606.10794}
}
```
