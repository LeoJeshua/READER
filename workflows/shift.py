#!/usr/bin/env python3
"""Evaluate frozen enrollment probes under deployment shift.

READER-Bench-Shift provides the shifted test conditions of its 30 sources.
Their probes are fitted on the training split only. Each test condition is
then scored without retraining: held-out Agent prompts, three unseen domains,
a higher temperature, a neutral-style system prompt, and five-turn
conversations (self rollout and a fixed-history fifth turn).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from common import load_proxy

from llm_api_provenance.artifacts import atomic_json
from llm_api_provenance.data.records import ResponseRecord
from llm_api_provenance.data.release import (
    READER_BENCH_SHIFT,
    SHIFT_VARIANT,
    HubDataset,
)
from llm_api_provenance.evaluation.protocol import prompt_grouped_folds
from llm_api_provenance.evaluation.shift import (
    TRAINING_REGIMES,
    accuracy_at_1,
    accuracy_at_100,
    conversation_prefix_accuracy,
)
from llm_api_provenance.features.io import load_features, save_features
from llm_api_provenance.inputs import add_input_form_argument
from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader
from llm_api_provenance.methods.reader_features import select_features
from llm_api_provenance.training.probe import fit_source_probe

# Conditions scored by every training mixture, and by the Agent-only probe.
DOMAIN_TESTS = ("agent", "math", "medical", "physics")
AGENT_TESTS = ("agent_temp1", "agent_neutral", "agent_filling")


def _panels(dataset: HubDataset) -> list[tuple[str, str]]:
    return [
        (subset, split)
        for subset in dataset.manifest["configs"]
        for split in dataset.splits(subset)
    ]


def _rows(dataset: HubDataset, subset: str, split: str) -> list[dict]:
    """Rows of one panel, ordered by source."""
    return dataset.rows(subset, split, dataset.labels(SHIFT_VARIANT))


def _extract(
    dataset,
    proxy,
    feature_dir: Path,
    *,
    device: str,
    tokens: int,
    early_exit: bool,
) -> None:
    reader = ProxyReader(
        ProxyConfig(
            model_name_or_path=proxy["model"],
            layer=int(proxy["layer"]),
            input_form=proxy["input_form"],
            max_length=int(proxy["max_length"]),
            batch_size=int(proxy["batch_size"]),
            device=device,
            dtype=proxy["dtype"],
            attention=proxy["attention"],
            early_exit=early_exit,
            max_response_tokens=tokens,
        )
    )
    try:
        for subset, split in _panels(dataset):
            path = feature_dir / f"{subset}-{split}.npz"
            if path.exists():
                continue
            # The proxy reads the current user turn and its response only;
            # earlier conversation turns are never concatenated.
            records = [
                ResponseRecord.from_dict(row) for row in _rows(dataset, subset, split)
            ]
            save_features(path, reader.extract(records))
    finally:
        reader.close()


def _load(dataset, feature_dir: Path, subset: str, split: str, classes: list[str]):
    """Fingerprints aligned with the released rows of one panel."""
    rows = _rows(dataset, subset, split)
    batch = select_features(load_features(feature_dir / f"{subset}-{split}.npz"))
    if batch.labels != [row["label"] for row in rows] or batch.sample_ids != [
        row["sample_id"] for row in rows
    ]:
        raise ValueError(f"features of {subset}/{split} do not match the dataset")
    index = {label: position for position, label in enumerate(classes)}
    return (
        batch.features,
        np.asarray([index[row["label"]] for row in rows], dtype=np.int64),
        np.asarray([row["sample_id"] for row in rows], dtype=object),
        np.asarray([row.get("turn_index", 1) for row in rows], dtype=np.int64),
    )


def _score(probe, panel) -> dict:
    features, targets, prompt_ids, _turns = panel
    logp = probe.log_probabilities(features)
    return {
        "k1": accuracy_at_1(logp, targets),
        "k100": accuracy_at_100(logp, targets, prompt_ids),
    }


def evaluate(dataset: HubDataset, feature_dir: Path, *, device: str) -> dict:
    classes = sorted(dataset.labels(SHIFT_VARIANT))
    agent = _load(dataset, feature_dir, "agent", "train", classes)
    extra = {
        name: _load(dataset, feature_dir, name, "train", classes)
        for name in ("medical", "physics")
    }
    tests = {
        name: _load(dataset, feature_dir, name, "test", classes)
        for name in (*DOMAIN_TESTS, *AGENT_TESTS, "agent_rollout")
    }
    # Recover the five prompt folds; fold 0 is the released test split.
    prompt_ids = sorted(set(agent[2]) | set(dataset.test_sample_ids))
    fold_of = {
        prompt_ids[index]: fold
        for fold, (_train, held_out) in enumerate(prompt_grouped_folds(prompt_ids))
        for index in held_out
    }
    if {p for p, fold in fold_of.items() if fold == 0} != set(dataset.test_sample_ids):
        raise ValueError("prompt folds disagree with the released test split")
    agent_fold = np.asarray([fold_of[prompt] for prompt in agent[2]])

    report: dict = {"training_regimes": {}}
    for regime, (folds, domains) in TRAINING_REGIMES.items():
        chosen = np.isin(agent_fold, folds)
        features = [agent[0][chosen]] + [extra[name][0] for name in domains]
        targets = [agent[1][chosen]] + [extra[name][1] for name in domains]
        probe, fit = fit_source_probe(
            np.concatenate(features), np.concatenate(targets), classes, device=device
        )
        row = {
            "train_responses": int(sum(len(part) for part in targets)),
            "fit": fit,
            "tests": {name: _score(probe, tests[name]) for name in DOMAIN_TESTS},
        }
        if regime == "agent400":
            row["tests"].update(
                {name: _score(probe, tests[name]) for name in AGENT_TESTS}
            )
            # Rollout rows are ordered by source, conversation, then turn.
            rollout = tests["agent_rollout"]
            conversation = np.unique(rollout[2], return_inverse=True)[1]
            order = np.lexsort((rollout[3], conversation, rollout[1]))
            logp = probe.log_probabilities(rollout[0][order])
            turns = logp.reshape(-1, 5, len(classes))
            row["tests"]["agent_rollout"] = conversation_prefix_accuracy(
                turns, rollout[1][order].reshape(-1, 5)[:, 0]
            )
        report["training_regimes"][regime] = row
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_form_argument(parser)
    parser.add_argument("--proxy-tag", required=True)
    parser.add_argument(
        "--stage", choices=("extract", "evaluate", "all"), default="all"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--proxy-config", type=Path, default=Path("configs/proxies.yaml")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("private/outputs/shift")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--response-tokens",
        type=int,
        default=128,
        help="fingerprint only this many leading response tokens in every panel",
    )
    parser.add_argument(
        "--early-exit", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()

    dataset = HubDataset(args.data_root, READER_BENCH_SHIFT)
    proxy = load_proxy(args.proxy_config, args.proxy_tag, args.input_form)
    if args.early_exit is None:
        args.early_exit = proxy["early_exit"]
    run_root = args.output_root / args.proxy_tag / args.input_form
    feature_dir = run_root / "features"
    if args.stage in {"extract", "all"}:
        _extract(
            dataset,
            proxy,
            feature_dir,
            device=args.device,
            tokens=args.response_tokens,
            early_exit=args.early_exit,
        )
    if args.stage in {"evaluate", "all"}:
        report = {
            "schema_version": 1,
            "protocol": "reader_bench_shift_frozen_probe_v1",
            "variant": SHIFT_VARIANT,
            "proxy": args.proxy_tag,
            "layer": int(proxy["layer"]),
            "input_form": args.input_form,
            "response_tokens": args.response_tokens,
            "n_sources": len(dataset.labels(SHIFT_VARIANT)),
            **evaluate(dataset, feature_dir, device=args.device),
            "retrained_on_test_conditions": False,
            "complete": True,
        }
        atomic_json(run_root / "report.json", report)
        print(json.dumps(report["training_regimes"]["agent400"]["tests"], indent=2))


if __name__ == "__main__":
    main()
