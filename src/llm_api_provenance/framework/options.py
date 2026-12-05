"""Builtin option defaults and validation, without importing model libraries."""

from __future__ import annotations

import math

CLOSED_SET = {
    "split": "train_test",
    "budgets": [1, 5, 10, 20, 50, 100],
    "grouping_seeds": [42, 43, 44],
    "n_splits": 5,
    "split_seed": 42,
}
RELATIONSHIP = {"split_protocol": "pair_disjoint", "svm_c": 1.0}
METHODS = {
    "reader": {
        "features": None,
        "component": "dc-ac",
        "model_name_or_path": None,
        "layer": None,
        "max_length": 1024,
        "batch_size": 4,
        "dtype": "bfloat16",
        "attention": "auto",
        "early_exit": False,
        "max_response_tokens": None,
    },
    "dna_dynamic": {
        "features": None,
        "model_name_or_path": None,
        "batch_size": 32,
        "max_length": None,
        "normalize": False,
    },
    "dna_static": {
        "features": None,
        "vectors": None,
        "n_components": 128,
        "seed": 42,
        "model_name_or_path": None,
        "batch_size": 32,
        "max_length": None,
        "normalize": False,
    },
    "deberta": {
        "model_name_or_path": "microsoft/deberta-v3-large",
        "train_batch_size": 16,
        "eval_batch_size": 64,
        "max_length": 256,
        "epochs": 2,
        "learning_rate": 6e-6,
        "weight_decay": 0.01,
        "warmup_ratio": 0.06,
    },
    "llmmap": {
        "model_name_or_path": "intfloat/multilingual-e5-large-instruct",
        "batch_size": 256,
        "max_length": 512,
        "max_response_chars": 650,
        "max_response_tokens": None,
        "local_files_only": False,
    },
    "mpt": {},
    "phylolm": {},
}
LLMMAP_EVALUATION = {
    **CLOSED_SET,
    "epochs": 6,
    "learning_rate": 1e-4,
    "batch_size": 64,
    "num_workers": 0,
    "train_seed": 4242,
}


def _merge(values, defaults, section):
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(f"unknown {section} options: {sorted(unknown)}")
    return {**defaults, **values}


def _check(values):
    positive_int = {
        "batch_size",
        "train_batch_size",
        "eval_batch_size",
        "max_length",
        "max_response_tokens",
        "max_response_chars",
        "n_components",
        "epochs",
    }
    nonnegative_int = {"layer", "seed", "split_seed", "train_seed", "num_workers"}
    booleans = {"early_exit", "normalize", "local_files_only"}
    strings = {"model_name_or_path", "features", "vectors"}
    choices = {
        "component": {"dc", "ac", "dc-ac"},
        "dtype": {"float32", "float16", "bfloat16"},
        "attention": {"auto", "eager", "sdpa", "flash_attention_2"},
        "split_protocol": {"pair_disjoint", "model_disjoint", "family_disjoint"},
        "split": {"train_test", "cross_validation"},
    }
    for key, value in values.items():
        if value is None:
            if key not in {
                "features",
                "vectors",
                "model_name_or_path",
                "layer",
                "max_length",
                "max_response_tokens",
                "max_response_chars",
            }:
                raise ValueError(f"{key} cannot be null")
            continue
        if key in positive_int | nonnegative_int | {"n_splits"}:
            minimum = 1 if key in positive_int else 2 if key == "n_splits" else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        elif key in booleans and type(value) is not bool:
            raise ValueError(f"{key} must be boolean")
        elif key in strings and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be a nonempty string")
        elif key in choices and (
            not isinstance(value, str) or value not in choices[key]
        ):
            raise ValueError(f"{key} must be one of {sorted(choices[key])}")
        elif key in {"budgets", "grouping_seeds"}:
            minimum = 1 if key == "budgets" else 0
            if (
                not isinstance(value, (list, tuple))
                or not value
                or any(type(v) is not int or v < minimum for v in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError(f"{key} must contain distinct integers >= {minimum}")
        elif key in {"learning_rate", "svm_c", "weight_decay", "warmup_ratio"}:
            if (
                type(value) not in {int, float}
                or not math.isfinite(value)
                or value < 0
                or (key in {"learning_rate", "svm_c"} and value == 0)
                or (key == "warmup_ratio" and value > 1)
            ):
                raise ValueError(f"invalid {key}: {value!r}")


def layer_for(layer, input_form: str):
    """Readout layer of one input form.

    A preset gives either one layer or a mapping such as ``{ur: 19, r: 21}``,
    because the layer is selected separately for each input form.
    """
    if not isinstance(layer, dict):
        return layer
    form = str(input_form).lower()
    if set(layer) - {"ur", "r"} or form not in layer:
        raise ValueError(f"layer must be an integer or give a layer for {form!r}")
    return layer[form]


def resolve_options(config):
    """Return checked method/task options used by both validate and execution."""
    method = _merge(config.method_options, METHODS[config.method], "method_options")
    if "layer" in method:
        method["layer"] = layer_for(method["layer"], config.input_form)
    defaults = (
        RELATIONSHIP
        if config.task.type == "relationship_binary"
        else LLMMAP_EVALUATION
        if config.method == "llmmap"
        else CLOSED_SET
    )
    evaluation = _merge(config.evaluation, defaults, "evaluation")
    _check(method)
    _check(evaluation)
    if config.method in {"reader", "dna_dynamic"}:
        if method["features"]:
            extraction = set(config.method_options) - {"features", "component"}
            if extraction:
                raise ValueError(
                    "cached features cannot be combined with extraction options"
                )
        elif not method["model_name_or_path"]:
            raise ValueError("method_options.model_name_or_path is required")
        if (
            config.method == "reader"
            and not method["features"]
            and method["layer"] is None
        ):
            raise ValueError("method_options.layer is required")
    if config.method == "dna_static":
        if (
            sum(bool(method[k]) for k in ("features", "vectors", "model_name_or_path"))
            != 1
        ):
            raise ValueError(
                "dna_static requires exactly one of "
                "features, vectors or model_name_or_path"
            )
        if not method["model_name_or_path"] and set(config.method_options) & {
            "batch_size",
            "max_length",
            "normalize",
        }:
            raise ValueError(
                "cached DNA inputs cannot be combined with encoder options"
            )
    if (
        config.method in {"reader", "deberta", "llmmap"}
        and method["max_length"] is None
    ):
        raise ValueError("max_length cannot be null")
    return method, evaluation


def validate_config(config):
    resolve_options(config)
    dataset = config.dataset
    if bool(dataset.pairs) != bool(dataset.splits):
        raise ValueError("dataset.pairs and dataset.splits must be supplied together")
    if config.task.type == "relationship_binary":
        if dataset.name != "bench-a-derived" and not dataset.pairs:
            raise ValueError("custom relationship datasets require pairs and splits")
    elif dataset.pairs or dataset.splits:
        raise ValueError("closed-set datasets do not take pairs or splits")
    if dataset.name in {"agent", "math"}:
        if dataset.variant not in {"30-way", "100-way"}:
            raise ValueError("dataset.variant must be 30-way or 100-way")
    elif dataset.name != "bench-a-derived" and not dataset.responses:
        raise ValueError("custom datasets require dataset.responses")
