# Reproducing the experiments with matched input forms

Use these configurations to evaluate the implemented paper methods under a
shared input and evaluation protocol. UR (user query and response) and R
(response only) are equal experimental conditions, each with separate artifacts.
UR is the form used in the paper and the default wherever `input_form` or
`--input-form` is left out.

Report method comparisons in two panels: **all UR** and **all R**. Within each
panel, keep the dataset, source roster, split protocol and query budgets fixed.
Compare a method's UR and R runs to measure the effect of the input form. Paired
presets share all settings except `input_form`; each method retains its own
encoder and training settings. MPT and PhyloLM appear only in the R panel.

## Files to start with

| Files | Purpose |
| --- | --- |
| [`README.md`](../../README.md), [`pyproject.toml`](../../pyproject.toml) | Installation, dependencies and quick start |
| `agent/*.yaml`, `bench-a/*.yaml` | Complete method/input-form experiment selection |
| [`../datasets/`](../datasets/), [`../tasks/`](../tasks/) | Shared datasets, candidate sets, splits and evaluation budgets |
| [`../methods/`](../methods/) | Model identifiers, layers and method settings |
| [`data/README.md`](../../data/README.md) | Mirroring and validating the three datasets |
| [`workflows/`](../../workflows/) | Relationship splits, component and input ablations, layer scans and stress tests |

Run commands from the repository root after installation. `provenance data
download` mirrors READER-Bench, READER-Bench-Shift and Bench-A-derived under
`data/`; together with the configs it is sufficient to start fresh experiments. Output directories are
created locally during execution.

## Run the comparisons

| Task | Method presets | Forms |
| --- | --- | --- |
| Agent, 100-way | READER: eight proxy models | UR, R |
| Agent, 100-way | DNA: MPNet, BGE-large, Qwen3-Embedding-8B | UR, R |
| Agent, 100-way | DeBERTa-v3-large, LLMmap/E5-large-instruct | UR, R |
| Bench-A | READER: four main proxies | UR, R |
| Bench-A | Static DNA: MPNet, BGE-large, Qwen3-Embedding-8B | UR, R |
| Bench-A | MPT, PhyloLM | R |

```bash
provenance validate --config configs/paper/agent/*.yaml configs/paper/bench-a/*.yaml

# Agent: 13 configurations per input form, train/test by default.
provenance run --config configs/paper/agent/*-ur.yaml
provenance run --config configs/paper/agent/*-r.yaml

# The five-fold protocol reported in the paper, reusing extracted fingerprints.
provenance run --config configs/paper/agent/reader-*-ur.yaml \
  --split cross_validation --stage evaluate

# Math for the same presets, scored by the models fitted above.
provenance math --config configs/paper/agent/*-ur.yaml
provenance math --config configs/paper/agent/*-r.yaml

# Bench-A: 7 UR configurations; 9 R configurations including MPT and PhyloLM.
python workflows/bench_a.py --config configs/paper/bench-a/*-ur.yaml
python workflows/bench_a.py --config configs/paper/bench-a/*-r.yaml
```

Single Bench-A presets use pair-disjoint evaluation and READER DC-AC. The batch
workflow evaluates all three split protocols and all three READER components,
reusing extracted features. Static DNA presets perform encoding and vector
construction automatically. Completed reports feed `provenance paper-report`.
For a single-model trial, pass one YAML such as
`configs/paper/agent/reader-qwen35_9b-r.yaml` to `provenance run --config`.

To enroll the 30 sources of READER-Bench-Shift instead, extend the desired
Agent run and override `dataset.variant: 30-way`. To change READER components, override
`method_options.component` and use a distinct `name`. Method model identifiers,
layers and extraction settings live under `configs/methods/`; task budgets and
split settings live under `configs/tasks/`. UR/R presets never inherit from one
another.

## Evaluation protocol

The Agent task uses the 100-way roster and 500 prompts per source. Five folds (seed
42) group all sources' responses to the same prompt together. The released
`test` split is the first fold and `train` is the other four, so the default
`evaluation.split: train_test` fits one probe on 400 prompts per source and
scores the remaining 100. `evaluation.split: cross_validation`, or `--split
cross_validation` on the command line, holds out each fold in turn; this is the
protocol reported in the paper, and its first fold equals the train/test
result. DeBERTa and LLMmap train one model per held-out fold, so cross-validation
costs five training runs for them. Cross-validation reports are written to a
`cross_validation/` subdirectory of the run. READER uses
response-token DCT-II coefficients divided by the square root of response length;
DC-AC concatenates modes zero and one without a projection. UR includes the user
query in the model input; R supplies only the response. Both reduce the response
span and use the same evaluation protocol.

Each held-out fold fits its own standardizer and linear probe on 400 prompts per source.
The probe uses 40 full-batch Adam steps, learning rate 1e-3, cosine horizon 100,
and weight-only L2 with C=1. Query budgets are 1, 5, 10, 20, 50 and 100; grouping
seeds are 42, 43 and 44. Evidence sums prior-corrected log posteriors. Reports
retain grouping-seed and fold summaries separately, since pooled OOF macro-F1
and mean per-fold macro-F1 need not agree.

The Bench-A-derived task has 116 balanced relationship pairs over 67 models and 600 aligned
prompts. READER uses mean aligned-prompt cosine scores for DC and AC, followed
by a split-local standardizer and linear SVM. The released pair-disjoint protocol
has 20 splits with a 4:1 train/test ratio; model- and family-disjoint splits are
also supplied. Each proxy is read at the layer selected on the Agent task for
the same input form; no layer is chosen on Bench-A-derived.

With response-only input the response starts at the first position of the
sequence. Llama-3.1-8B and Ministral-3-8B give that position a hidden state
tens to hundreds of times larger than any other, so it dominates their R
fingerprints, the cosine scores of all pairs nearly coincide, and their R
results on Bench-A-derived are close to chance. With UR input the position
belongs to the prompt prefix and lies outside the response span. The Agent
probe standardizes every dimension and is not affected.

## Diagnostics and reporting

```bash
python workflows/input_ablation.py --config configs/runs/reader-agent-ur.yaml
python workflows/layer_scan.py --input-form ur --proxy-tag qwen35_9b --stage evaluate
python workflows/temporal_controls.py --input-form ur --proxy-tag qwen35_9b --stage all
python workflows/stress_tests.py --input-form ur --proxy-tag qwen35_9b --variant 100-way --condition all --stage all
provenance report --root private/outputs --output private/outputs/summary.csv
provenance paper-report --root private/outputs --output-dir private/outputs/paper
```

The exported CSV retains `input_form`, `component`, `split`, `split_protocol`
and `aggregation`. `provenance report` and `provenance paper-report` refuse to
mix train/test and cross-validation runs; pass `--split` when both exist. Select matching values when constructing comparison tables;
present UR and R as separate panels and fold/grouping-seed summaries separately.
The input-ablation workflow runs both input forms of one READER preset.
Use the paired YAMLs above for baseline input comparisons.

`provenance math` scores the Math responses of the enrolled sources with
the probe or checkpoint that `provenance run` saved, for every Agent preset;
nothing is refitted. With `--split cross_validation` the five fold models score
all Math prompts and the report gives their mean and their
log-posterior ensemble.

Run enrollment before stress tests. With the default split, the single
train-split probe scores the controlled-length test prompts and all Math
prompts. With `--split cross_validation`, controlled-length responses reuse the
probe that excluded the matching prompt, and Math reuses all five fold probes
on unseen prompts, with fold-model and log-posterior-ensemble statistics kept
separate.

The layer scan and the temporal controls follow the same convention: by
default they fit on the `train` split and report on the `test` split, and
`--split cross_validation` holds out each of the five folds in turn, writing to
a `cross_validation/` subdirectory.

The layer workflow has three stages over one cache of all layers. `--stage
select` chooses the readout layer inside the training set: its prompts keep
their four folds, every Transformer block gets a DC-AC probe fitted on three
folds and validated on the fourth, and the block with the highest mean
validation accuracy wins, exact ties going to the shallower block. The result
is written to `selection.json`; the preset layers in `configs/methods/` are the
selections on the `train` split of the `100-way` candidate set. The layer is
selected once per input form, so a preset holds `layer: {ur: ..., r: ...}` and
every run reads the entry of its `input_form`; a single integer serves both
forms. `--stage evaluate` reports the held-out accuracy of every layer and is a
diagnostic only.

`python workflows/shift.py --input-form ur --proxy-tag qwen35_9b` evaluates
deployment shift on READER-Bench-Shift: probes of its `30-way` sources fitted
on the `train` split are scored on every shifted test subset without
retraining, using the first 128 response tokens.

## Unknown-source rejection

```bash
provenance open-set --config configs/paper/agent/reader-*-ur.yaml
provenance open-set --config configs/paper/agent/dna_dynamic-*-r.yaml \
  configs/paper/agent/deberta-r.yaml configs/paper/agent/llmmap-ur.yaml
```

The 100 enrolled sources are the known classes. The 65 other sources of
READER-Bench are split once into 25 calibration and 40 test sources; they are
never enrolled. One rotation uses three disjoint prompt folds:

| Stage | Sources × prompts per source |
| --- | --- |
| Fit the classifier | 100 known × 300 |
| Calibrate the rejection threshold | (100 known + 25 unknown) × 100 |
| Report | (100 known + 40 unknown) × 100 |

The default rotation tests on the released `test` split, calibrates on the
next fold and trains on the remaining three; `--split cross_validation` runs
all five rotations, as reported in the paper. For `K` responses of one source
the acceptance score is the largest mean class log probability. The default
threshold is the lowest value that rejects more than 95% of the unknown
calibration packets; `--scores`, `--threshold-rules` and `--decision-modes`
select the other calibrated variants. Reports list unknown rejection, unknown
detection AUROC, known acceptance and known attribution accuracy per `K`.
READER reads the preset layer of `configs/methods/`, selected on the `train`
split; the paper repeats the selection inside the training set of each
rotation.

## Cost profile

Every `provenance run` report has a `cost` section measured during that run:

| Field | Meaning |
| --- | --- |
| `extraction.seconds_per_response` | Fingerprint or embedding time per response at the configured batch size |
| `extraction.encoder_parameters` | Parameters that actually ran; layers above an early-exit readout are excluded |
| `trainable_parameters` | Parameters fitted for the candidate set |
| `fit_seconds` | Time to fit on one training set, starting from extracted fingerprints |
| `audit_parameters` | Encoder plus classifier parameters on the path from a response to its scores |
| `audit_seconds_per_response` | Extraction plus scoring time per response |

Fine-tuned DeBERTa has no extraction stage, so all of its parameters are both
trained and on the audit path. Timings exclude model loading and disk I/O and
depend on the hardware; compare methods on the same machine. `provenance
report` exports these fields as rows with `aggregation: cost`.

Run artifacts use `private/outputs/<dataset>/<variant>/<task>/<mode>/<method>/<name>/<ur|r>/`;
extracted fingerprints stay there and are shared by both evaluation splits.
Rebuildable intermediates use the corresponding path under `private/cache/`.
READER disables the forward KV cache and releases raw activations after each batch.

The coverage table defines the executable comparison suite. Fine-tuned DNA is
not currently implemented and is excluded from this suite.
