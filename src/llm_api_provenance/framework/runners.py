"""Connect methods to configurable datasets and tasks."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from llm_api_provenance.framework.config import ExperimentConfig
from llm_api_provenance.framework.datasets import load_responses, relationship_paths
from llm_api_provenance.framework.options import resolve_options

# Math fingerprints of a run; `provenance math` and the stress workflow share them.
MATH_FEATURES = "math-features.npz"


def _record_layer(report, metadata):
    """State the layer the fingerprints were read at.

    The recorded configuration may hold one layer per input form.
    """
    if metadata.get("layer") is not None:
        report["layer"] = metadata["layer"]
    return report


def _feature_task(config, feature_path):
    from llm_api_provenance.features.io import load_features
    from llm_api_provenance.inputs import require_input_form
    from llm_api_provenance.tasks.closed_set import evaluate

    batch = load_features(feature_path)
    require_input_form(batch.metadata, config.input_form)
    if config.task.type == "relationship_binary":
        return _record_layer(_relationship(config, feature_path), batch.metadata)
    method_options, options = resolve_options(config)
    if config.method == "reader":
        from llm_api_provenance.methods.reader_features import select_features

        batch = select_features(batch, method_options["component"])
    report = evaluate(
        batch,
        config.output_dir / "report.json",
        config.output_dir / "artifacts",
        input_form=config.input_form,
        device=config.device,
        **options,
    )
    report["feature_source"] = str(feature_path)
    return _record_layer(report, batch.metadata)


def extract_features(config: ExperimentConfig, records, path: Path) -> Path:
    """Fingerprint ``records`` with the configured reader and store the result.

    The extraction time and the parameters that actually ran are stored with
    the features, so every later evaluation can report its full cost.
    """
    from llm_api_provenance.cost import executed_parameters, per_response, timed
    from llm_api_provenance.features.io import save_features

    options, _ = resolve_options(config)
    options.pop("features")
    options.pop("component", None)
    if config.method == "reader":
        from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader

        reader = ProxyReader(
            ProxyConfig(input_form=config.input_form, device=config.device, **options)
        )
        encoder = getattr(reader, "model", None)
    elif config.method == "dna_dynamic":
        from llm_api_provenance.methods.dna_dynamic import (
            SentenceEmbeddingReader,
            SentenceEncoderConfig,
        )

        reader = SentenceEmbeddingReader(
            SentenceEncoderConfig(
                input_form=config.input_form, device=config.device, **options
            )
        )
        encoder = getattr(reader, "encoder", None)
    else:
        raise ValueError(f"{config.method} has no feature extraction stage")
    try:
        with executed_parameters(encoder) as executed:
            batch, seconds = timed(lambda: reader.extract(records))
        batch.metadata["cost"] = {
            "responses": len(records),
            "seconds": seconds,
            "seconds_per_response": per_response(seconds, len(records)),
            "batch_size": options.get("batch_size"),
            "encoder_parameters": executed["parameters"] or None,
            "device": config.device,
        }
        save_features(path, batch)
    finally:
        reader.close()
    return path


def _run_features(config: ExperimentConfig, *, stage="all"):
    options, _ = resolve_options(config)
    cached = options["features"]
    if stage == "evaluate":
        return _feature_task(
            config, Path(cached) if cached else config.run_dir / "features.npz"
        )
    if cached:
        if stage == "extract":
            raise ValueError("cached features require evaluate or all stage")
        return _feature_task(config, Path(cached))
    path = extract_features(
        config,
        load_responses(
            config.dataset,
            allow_empty=config.task.type == "relationship_binary",
        ),
        config.run_dir / "features.npz",
    )
    if stage == "extract":
        return {"complete": True, "stage": "extract", "feature_source": str(path)}
    return _feature_task(config, path)


def run_reader(config: ExperimentConfig, *, stage="all"):
    return _run_features(config, stage=stage)


def run_dna_dynamic(config: ExperimentConfig, *, stage="all"):
    return _run_features(config, stage=stage)


def _relationship(config, feature_path=None, vector_path=None):
    from llm_api_provenance.data.records import read_rows, read_splits
    from llm_api_provenance.inputs import require_input_form
    from llm_api_provenance.methods.mpt import similarity as mpt
    from llm_api_provenance.methods.pairwise import vector_distances
    from llm_api_provenance.methods.phylolm import similarity as phylolm
    from llm_api_provenance.methods.reader_features import reader_pair_features
    from llm_api_provenance.tasks.relationship import evaluate_pair_features

    method_options, options = resolve_options(config)
    pairs_path, splits_path = relationship_paths(
        config.dataset, options["split_protocol"]
    )
    pairs = read_rows(pairs_path)
    splits = read_splits(splits_path)
    if feature_path is not None:
        values = reader_pair_features(feature_path, pairs)[method_options["component"]]
    elif vector_path is not None:
        with np.load(vector_path, allow_pickle=True) as archive:
            require_input_form(
                json.loads(str(archive["metadata"].item())), config.input_form
            )
            vectors = dict(
                zip(archive["model_names"].tolist(), archive["vectors"], strict=True)
            )
        values = vector_distances(pairs, vectors)[:, None]
    else:
        panel = {}
        for record in load_responses(config.dataset, allow_empty=True):
            rows = panel.setdefault(record.label, {})
            if record.sample_id in rows:
                raise ValueError("duplicate prompt in model response panel")
            rows[record.sample_id] = record.response
        similarity = {"mpt": mpt, "phylolm": phylolm}[config.method]
        scores = []
        for pair in pairs:
            left, right = panel[pair["model_a"]], panel[pair["model_b"]]
            if set(left) != set(right):
                raise ValueError("relationship panels must have aligned prompt IDs")
            ids = sorted(left)
            scores.append(similarity([left[i] for i in ids], [right[i] for i in ids]))
        values = np.asarray(scores)[:, None]
    return {
        "task": "relationship_binary",
        "split_protocol": options["split_protocol"],
        "methods": evaluate_pair_features(
            pairs, splits, {config.method: values}, svm_c=options["svm_c"]
        ),
        "complete": True,
    }


def run_response_similarity(config):
    if config.method_options:
        raise ValueError("response similarity methods take no method_options")
    return _relationship(config)


def run_dna_static(config):
    from llm_api_provenance.methods.dna_static import build_vectors

    options, _ = resolve_options(config)
    if options["vectors"]:
        if options["features"]:
            raise ValueError("specify features or vectors, not both")
        return _relationship(config, vector_path=Path(options["vectors"]))
    if options["model_name_or_path"]:
        from llm_api_provenance.features.io import save_features
        from llm_api_provenance.methods.dna_dynamic import (
            SentenceEmbeddingReader,
            SentenceEncoderConfig,
        )

        reader = SentenceEmbeddingReader(
            SentenceEncoderConfig(
                **{
                    key: options[key]
                    for key in (
                        "model_name_or_path",
                        "batch_size",
                        "max_length",
                        "normalize",
                    )
                },
                input_form=config.input_form,
                device=config.device,
            )
        )
        feature_path = config.output_dir / "features.npz"
        try:
            save_features(
                feature_path,
                reader.extract(load_responses(config.dataset, allow_empty=True)),
            )
        finally:
            reader.close()
        options["features"] = str(feature_path)
    path = config.output_dir / "vectors.npz"
    build_vectors(
        Path(options["features"]),
        path,
        n_components=options["n_components"],
        seed=options["seed"],
        device=config.device,
        input_form=config.input_form,
    )
    return _relationship(config, vector_path=path)


def run_deberta(config):
    from llm_api_provenance.methods.deberta import train_and_evaluate

    options, evaluation = resolve_options(config)
    return train_and_evaluate(
        records=load_responses(config.dataset),
        data_root=config.dataset.root,
        variant=config.dataset.variant,
        output_dir=config.output_dir,
        input_form=config.input_form,
        device=config.device,
        **options,
        **evaluation,
    )


def run_llmmap(config):
    from llm_api_provenance.methods.llmmap_cli import (
        cache_embeddings,
        train_and_evaluate,
    )

    options, evaluation = resolve_options(config)
    cache = config.cache_dir / "embeddings"
    cache_embeddings(
        records=load_responses(config.dataset),
        data_root=config.dataset.root,
        variant=config.dataset.variant,
        benchmark=config.dataset.name,
        output_dir=cache,
        input_form=config.input_form,
        device=config.device,
        **options,
    )
    return train_and_evaluate(
        cache_dir=cache,
        output_dir=config.output_dir,
        device=config.device,
        **evaluation,
    )


def execute_open_set(
    config: ExperimentConfig,
    *,
    scores=None,
    threshold_rules=None,
    decision_modes=None,
):
    """Unknown-source rejection with the method and options of a closed-set run.

    Enrolled-source fingerprints of an earlier ``provenance run`` are reused;
    only the unknown sources are fingerprinted here.
    """
    from llm_api_provenance.artifacts import atomic_json
    from llm_api_provenance.data.release import DatasetRelease
    from llm_api_provenance.tasks import open_set

    if config.task.type != "closed_set_multiclass" or config.dataset.responses:
        raise ValueError("open-set rejection requires a READER-Bench closed-set run")
    release = DatasetRelease(config.dataset.root)
    protocol = release.bench.manifest["open_set"]
    if (config.dataset.name, config.dataset.variant) != (
        "agent",
        protocol["known_variant"],
    ):
        raise ValueError(
            f"open-set rejection enrolls the {protocol['known_variant']} Agent sources"
        )
    method_options, evaluation = resolve_options(config)
    unknown_sources = release.unknown_sources()
    known = release.records(config.dataset.variant, "agent")
    unknown = release.source_records(
        unknown_sources["calibration"] + unknown_sources["test"], "agent"
    )
    directory = config.output_dir / "open_set"
    options = {
        "output": directory / "report.json",
        "artifacts_dir": directory / "artifacts",
        "method": f"{config.method}/{config.name}",
        "calibration_sources": unknown_sources["calibration"],
        "test_sources": unknown_sources["test"],
        "budgets": tuple(evaluation["budgets"]),
        "split": evaluation["split"],
        "split_seed": evaluation["split_seed"],
        "scores": tuple(scores or open_set.DEFAULT_SCORES),
        "threshold_rules": tuple(threshold_rules or open_set.DEFAULT_THRESHOLD_RULES),
        "decision_modes": tuple(decision_modes or open_set.DEFAULT_DECISION_MODES),
    }
    if config.method in {"reader", "dna_dynamic"}:
        from llm_api_provenance.features.io import load_features
        from llm_api_provenance.inputs import require_input_form
        from llm_api_provenance.methods.reader_features import select_features

        cached = method_options["features"]
        paths = {
            "known": Path(cached) if cached else config.run_dir / "features.npz",
            "unknown": config.run_dir / "unknown-features.npz",
        }
        batches = {}
        for group, records in (("known", known), ("unknown", unknown)):
            if not paths[group].exists():
                extract_features(config, records, paths[group])
            batch = load_features(paths[group])
            require_input_form(batch.metadata, config.input_form)
            if batch.labels != [r.label for r in records] or batch.sample_ids != [
                r.sample_id for r in records
            ]:
                raise ValueError(f"{paths[group]} does not match the {group} panel")
            if config.method == "reader":
                batch = select_features(batch, method_options["component"])
            batches[group] = batch
        report = open_set.evaluate_features(
            batches["known"], batches["unknown"], device=config.device, **options
        )
        _record_layer(report, batches["known"].metadata)
    elif config.method == "llmmap":
        from llm_api_provenance.methods import llmmap_cli

        caches = {
            "known": config.cache_dir / "embeddings",
            "unknown": config.cache_dir / "unknown-embeddings",
        }
        for group, records in (("known", known), ("unknown", unknown)):
            llmmap_cli.cache_embeddings(
                records=records,
                data_root=config.dataset.root,
                variant=config.dataset.variant
                if group == "known"
                else f"{config.dataset.variant}-unknown",
                benchmark=config.dataset.name,
                output_dir=caches[group],
                input_form=config.input_form,
                device=config.device,
                **method_options,
            )
        report = llmmap_cli.open_set(
            known_cache=caches["known"],
            unknown_cache=caches["unknown"],
            device=config.device,
            **{
                key: evaluation[key]
                for key in (
                    "epochs",
                    "learning_rate",
                    "batch_size",
                    "num_workers",
                    "train_seed",
                )
            },
            **options,
        )
    elif config.method == "deberta":
        from llm_api_provenance.methods import deberta

        report = deberta.open_set(
            known_records=known,
            unknown_records=unknown,
            input_form=config.input_form,
            device=config.device,
            **method_options,
            **options,
        )
    else:
        raise ValueError(f"{config.method} has no open-set rejection evaluation")
    report["experiment"] = json.loads(json.dumps(asdict(config), default=str))
    report["input_form"] = config.input_form
    atomic_json(options["output"], report)
    return report


def execute_math(config: ExperimentConfig):
    """Score Math with the models an earlier ``provenance run`` fitted.

    Nothing is refit: the unseen-domain responses are fingerprinted or encoded
    once and scored by the saved probes or checkpoints of the enrollment run.
    """
    from llm_api_provenance.artifacts import atomic_json
    from llm_api_provenance.data.release import DatasetRelease
    from llm_api_provenance.reporting.runs import metric_rows

    if (
        config.task.type != "closed_set_multiclass"
        or config.dataset.name != "agent"
        or config.dataset.responses
    ):
        raise ValueError("Math scoring requires a READER-Bench run on Agent prompts")
    if not (config.output_dir / "report.json").is_file():
        raise FileNotFoundError(
            f"no enrollment under {config.output_dir}; "
            "run `provenance run` with this configuration and split first"
        )
    method_options, evaluation = resolve_options(config)
    records = DatasetRelease(config.dataset.root).records(
        config.dataset.variant, "math"
    )
    output = config.output_dir / "math" / "report.json"
    grouping = {
        "budgets": tuple(evaluation["budgets"]),
        "grouping_seeds": tuple(evaluation["grouping_seeds"]),
    }
    if config.method in {"reader", "dna_dynamic"}:
        from llm_api_provenance.experiments.stress import evaluate_external
        from llm_api_provenance.features.io import load_features

        path = config.run_dir / MATH_FEATURES
        if not path.exists():
            if method_options["features"]:
                raise ValueError(
                    "Math scoring fingerprints new responses; configure "
                    "method_options.model_name_or_path instead of cached features"
                )
            extract_features(config, records, path)
        batch = load_features(path)
        if batch.labels != [r.label for r in records] or batch.sample_ids != [
            r.sample_id for r in records
        ]:
            raise ValueError(f"{path} does not match the Math panel")
        report = evaluate_external(
            path,
            config.output_dir / "artifacts" / "probes",
            output,
            protocol="fold_model_ensemble",
            input_form=config.input_form,
            component=method_options.get("component"),
            **grouping,
        )
        _record_layer(report, batch.metadata)
    elif config.method == "llmmap":
        from llm_api_provenance.methods import llmmap_cli

        cache = config.cache_dir / "math-embeddings"
        llmmap_cli.cache_embeddings(
            records=records,
            data_root=config.dataset.root,
            variant=config.dataset.variant,
            benchmark="math",
            output_dir=cache,
            input_form=config.input_form,
            device=config.device,
            **method_options,
        )
        report = llmmap_cli.evaluate_external(
            cache_dir=cache,
            checkpoints_dir=config.output_dir / "checkpoints",
            output=output,
            protocol="fold_model_ensemble",
            device=config.device,
            batch_size=evaluation["batch_size"],
            num_workers=evaluation["num_workers"],
            split_seed=evaluation["split_seed"],
            **grouping,
        )
    elif config.method == "deberta":
        from llm_api_provenance.methods import deberta

        report = deberta.evaluate_external(
            records=records,
            checkpoints_dir=config.output_dir / "checkpoints",
            output=output,
            input_form=config.input_form,
            device=config.device,
            eval_batch_size=method_options["eval_batch_size"],
            max_length=method_options["max_length"],
            **grouping,
        )
    else:
        raise ValueError(f"{config.method} has no Math evaluation")
    report.update(
        {
            "benchmark": "math",
            "split": evaluation["split"],
            "experiment": json.loads(json.dumps(asdict(config), default=str)),
            "method": config.method,
            "input_form": config.input_form,
            "task": asdict(config.task),
            "result_schema": 1,
        }
    )
    report["metrics"] = metric_rows(report)
    atomic_json(output, report)
    return report


def execute(config, registry, *, stage="all"):
    if stage not in {"all", "extract", "evaluate"}:
        raise ValueError("stage must be all, extract, or evaluate")
    if stage != "all" and config.method not in {"reader", "dna_dynamic"}:
        raise ValueError("staged execution currently supports reader and dna_dynamic")
    config.validate_method(registry)
    from llm_api_provenance.artifacts import atomic_json as _atomic_json

    resolved = json.loads(json.dumps(asdict(config), default=str))
    manifest = config.output_dir / "experiment.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else dict(resolved)
    previous.pop("device", None)
    comparison = {key: value for key, value in resolved.items() if key != "device"}
    if previous != comparison:
        raise ValueError(
            "run configuration changed; choose a different experiment name"
        )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(manifest, resolved)
    runner = registry.get(config.method).resolve_runner()
    status_path = config.output_dir / "status.json"
    _atomic_json(status_path, {"state": "running", "stage": stage})
    try:
        report = runner(config) if stage == "all" else runner(config, stage=stage)
        if stage == "extract":
            _atomic_json(config.output_dir / "extraction.json", report)
        else:
            from llm_api_provenance.reporting.runs import metric_rows

            report["metrics"] = metric_rows(report)
            report["result_schema"] = 1
            report.update(
                {
                    "experiment": asdict(config),
                    "method": config.method,
                    "input_form": config.input_form,
                    "task": asdict(config.task),
                }
            )
            _atomic_json(
                config.output_dir / "report.json",
                json.loads(json.dumps(report, default=str)),
            )
        _atomic_json(status_path, {"state": "complete", "stage": stage})
        return report
    except Exception:
        _atomic_json(status_path, {"state": "failed", "stage": stage})
        raise
