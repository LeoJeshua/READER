"""Fine-tune DeBERTa for closed-set source classification."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from llm_api_provenance.artifacts import atomic_json
from llm_api_provenance.cost import audit_summary, parameter_count, timed
from llm_api_provenance.data.records import ResponseRecord
from llm_api_provenance.data.release import DatasetRelease
from llm_api_provenance.evaluation.grouped import (
    frozen_model_metrics,
    grouped_oof_metrics_detailed,
)
from llm_api_provenance.evaluation.protocol import (
    EVALUATION_SPLITS,
    evaluation_folds,
    held_out_rows,
)
from llm_api_provenance.inputs import (
    add_input_form_argument,
    format_input,
    normalize_input_form,
)
from llm_api_provenance.paths import form_directory


class _EncodedResponses(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = {key: value[index] for key, value in self.encodings.items()}
        row["labels"] = int(self.labels[index])
        return row


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _predict(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    values = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels")
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits
            values.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(values).astype(np.float32)


def _score(
    model,
    tokenizer,
    texts: list[str],
    *,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> np.ndarray:
    """Class log probabilities of ``texts`` in their given order."""
    loader = DataLoader(
        _EncodedResponses(texts, np.zeros(len(texts)), tokenizer, max_length),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8),
    )
    return _predict(model, loader, device)


class _FineTuner:
    """Fine-tune one sequence classifier per training set with fixed settings."""

    def __init__(
        self,
        model_name_or_path: str,
        classes: list[str],
        *,
        device: str,
        train_batch_size: int,
        eval_batch_size: int,
        max_length: int,
        epochs: int,
        learning_rate: float,
        weight_decay: float,
        warmup_ratio: float,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.classes = classes
        self.device = torch.device(device)
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.max_length = max_length
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=False,
            use_fast=True,
        )
        self.collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer, pad_to_multiple_of=8
        )

    def fit(self, texts: list[str], labels: np.ndarray, seed: int):
        """Return the fine-tuned model and its number of optimizer steps."""
        _seed(seed)
        data = _EncodedResponses(texts, labels, self.tokenizer, self.max_length)
        loader = DataLoader(
            data,
            batch_size=self.train_batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            collate_fn=self.collator,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            num_labels=len(self.classes),
            id2label=dict(enumerate(self.classes)),
            label2id={label: index for index, label in enumerate(self.classes)},
            # DeBERTa-v3 weights are stored in half precision, in which
            # fine-tuning diverges.
            dtype=torch.float32,
            trust_remote_code=False,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        total_steps = self.epochs * len(loader)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=round(self.warmup_ratio * total_steps),
            num_training_steps=total_steps,
        )
        model.train()
        for _epoch in range(self.epochs):
            for batch in loader:
                inputs = {key: value.to(self.device) for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("the training loss is not finite")
                loss.backward()
                optimizer.step()
                scheduler.step()
        return model, total_steps

    def score(self, model, texts: list[str]) -> np.ndarray:
        return _score(
            model,
            self.tokenizer,
            texts,
            batch_size=self.eval_batch_size,
            max_length=self.max_length,
            device=self.device,
        )


def _release() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_and_evaluate(
    *,
    data_root: Path,
    variant: str,
    model_name_or_path: str,
    output_dir: Path,
    device: str,
    train_batch_size: int,
    eval_batch_size: int,
    max_length: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    n_splits: int,
    split_seed: int,
    budgets: tuple[int, ...],
    grouping_seeds: tuple[int, ...],
    split: str = "train_test",
    input_form: str = "r",
    records: list[ResponseRecord] | None = None,
) -> dict[str, Any]:
    if records is None:
        release = DatasetRelease(data_root)
        records = release.records(variant, "agent")
    if not records:
        raise ValueError("records must be non-empty")
    input_form = normalize_input_form(input_form)
    texts = [format_input(row.prompt, row.response, input_form) for row in records]
    labels = [row.label for row in records]
    sample_ids = [row.sample_id for row in records]
    classes = sorted(set(labels))
    class_to_index = {label: index for index, label in enumerate(classes)}
    y = np.asarray([class_to_index[label] for label in labels], dtype=np.int64)
    tuner = _FineTuner(
        model_name_or_path,
        classes,
        device=device,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        max_length=max_length,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
    )
    oof_logp = np.full((len(records), len(classes)), np.nan, dtype=np.float32)
    fold_assignments = np.full(len(records), -1, dtype=np.int16)
    fold_reports = []
    parameters = 0
    folds = evaluation_folds(sample_ids, n_splits, split_seed, split)
    for fold_index, (train, test) in enumerate(folds):
        (model, total_steps), fit_seconds = timed(
            lambda train=train, seed=split_seed + fold_index: tuner.fit(
                [texts[index] for index in train], y[train], seed
            )
        )
        test_logp, score_seconds = timed(
            lambda test=test, model=model: tuner.score(
                model, [texts[index] for index in test]
            )
        )
        oof_logp[test] = test_logp
        fold_assignments[test] = fold_index
        checkpoint = output_dir / "checkpoints" / f"fold-{fold_index}"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tuner.tokenizer.save_pretrained(checkpoint)
        parameters = parameter_count(model)
        fold_reports.append(
            {
                "fold": fold_index,
                "train_responses": int(len(train)),
                "test_responses": int(len(test)),
                "optimizer_steps": total_steps,
                "fit_seconds": fit_seconds,
                "score_seconds": score_seconds,
            }
        )
        del model
        _release()
    scored = held_out_rows(fold_assignments, split)
    if np.isnan(oof_logp[scored]).any():
        raise AssertionError("incomplete DeBERTa held-out predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "oof_log_posteriors.npz",
        log_posteriors=oof_logp[scored],
        labels=y[scored],
        classes=np.asarray(classes, dtype=object),
        sample_ids=np.asarray(sample_ids, dtype=object)[scored],
        fold_assignments=fold_assignments[scored],
    )
    by_seed, summary, by_fold, fold_summary = grouped_oof_metrics_detailed(
        labels=[labels[index] for index in scored],
        classes=classes,
        fold_assignments=fold_assignments[scored],
        log_posteriors=oof_logp[scored],
        budgets=budgets,
        grouping_seeds=grouping_seeds,
    )
    report = {
        "schema_version": 1,
        "protocol": "deberta_prompt_grouped_dynamic_v1",
        "model": model_name_or_path,
        "input_form": input_form,
        "variant": variant,
        "n_responses": len(records),
        "n_sources": len(classes),
        "n_prompts": len(set(sample_ids)),
        "split": split,
        "n_scored_responses": int(len(scored)),
        "cost": audit_summary(
            # Fine-tuned classifiers have no separate extraction stage: every
            # parameter is trained and runs when a response is scored.
            {"encoder_parameters": 0, "seconds_per_response": 0.0},
            trainable_parameters=parameters,
            fit_seconds=[row["fit_seconds"] for row in fold_reports],
            fit_responses=fold_reports[0]["train_responses"],
            score_seconds=[row["score_seconds"] for row in fold_reports],
            scored_responses=len(scored),
        ),
        "folds": fold_reports,
        "configuration": {
            "input_form": input_form,
            "max_length": max_length,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "precision": "fp32",
        },
        "metrics_by_grouping_seed": by_seed,
        "metrics_across_grouping_seeds": summary,
        "metrics_by_fold": by_fold,
        "metrics_across_folds": fold_summary,
        "complete": True,
    }
    temporary = output_dir / f".report.json.tmp-{os.getpid()}"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output_dir / "report.json")
    return report


def evaluate_external(
    *,
    records: list[ResponseRecord],
    checkpoints_dir: Path,
    output: Path,
    device: str,
    eval_batch_size: int,
    max_length: int,
    budgets: tuple[int, ...],
    grouping_seeds: tuple[int, ...],
    input_form: str = "r",
) -> dict[str, Any]:
    """Score a response panel with the saved fold checkpoints; nothing is refit."""
    paths = sorted(checkpoints_dir.glob("fold-*"))
    if not paths:
        raise FileNotFoundError(f"no DeBERTa checkpoints under {checkpoints_dir}")
    input_form = normalize_input_form(input_form)
    texts = [format_input(row.prompt, row.response, input_form) for row in records]
    labels = [row.label for row in records]
    torch_device = torch.device(device)
    classes: list[str] | None = None
    fold_logp = []
    for path in paths:
        tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=False, use_fast=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32, trust_remote_code=False
        ).to(torch_device)
        fold_classes = [
            model.config.id2label[index] for index in range(model.config.num_labels)
        ]
        if classes is not None and fold_classes != classes:
            raise ValueError("fold checkpoints have different class rosters")
        classes = fold_classes
        fold_logp.append(
            _score(
                model,
                tokenizer,
                texts,
                batch_size=eval_batch_size,
                max_length=max_length,
                device=torch_device,
            )
        )
        del model
        _release()
    report = {
        "schema_version": 1,
        "protocol": "deberta_no_retraining_external_v1",
        "input_form": input_form,
        "fold_models": str(checkpoints_dir),
        "evaluation_protocol": "fold_model_ensemble",
        "enrollment_models": len(paths),
        "n_responses": len(records),
        "n_sources": len(classes),
        "n_prompts": len({row.sample_id for row in records}),
        "budgets": list(budgets),
        "grouping_seeds": list(grouping_seeds),
        **frozen_model_metrics(
            labels=labels,
            classes=classes,
            fold_log_posteriors=np.stack(fold_logp),
            budgets=budgets,
            grouping_seeds=grouping_seeds,
        ),
        "retrained": False,
        "complete": True,
    }
    atomic_json(output, report)
    return report


def open_set(
    *,
    known_records: list[ResponseRecord],
    unknown_records: list[ResponseRecord],
    output: Path,
    artifacts_dir: Path,
    model_name_or_path: str,
    device: str,
    train_batch_size: int,
    eval_batch_size: int,
    max_length: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    input_form: str = "r",
    split_seed: int = 42,
    **options: Any,
) -> dict[str, Any]:
    """Unknown-source rejection with a classifier fine-tuned per rotation."""
    from llm_api_provenance.tasks.open_set import evaluate

    input_form = normalize_input_form(input_form)
    texts = {
        group: [format_input(row.prompt, row.response, input_form) for row in records]
        for group, records in (("known", known_records), ("unknown", unknown_records))
    }
    classes = sorted({row.label for row in known_records})
    index = {label: position for position, label in enumerate(classes)}
    targets = np.asarray([index[row.label] for row in known_records], dtype=np.int64)
    tuner = _FineTuner(
        model_name_or_path,
        classes,
        device=device,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        max_length=max_length,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
    )

    def fit(train: np.ndarray, fold: int):
        _release()
        model, _steps = tuner.fit(
            [texts["known"][i] for i in train], targets[train], split_seed + fold
        )
        return lambda group, rows: tuner.score(model, [texts[group][i] for i in rows])

    return evaluate(
        classes=classes,
        known_labels=[row.label for row in known_records],
        known_ids=[row.sample_id for row in known_records],
        unknown_labels=[row.label for row in unknown_records],
        unknown_ids=[row.sample_id for row in unknown_records],
        fit=fit,
        output=output,
        artifacts_dir=artifacts_dir,
        split_seed=split_seed,
        **options,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    add_input_form_argument(parser)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--variant", default="100-way")
    parser.add_argument("--model", default="microsoft/deberta-v3-large")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--split", choices=EVALUATION_SPLITS, default="train_test")
    args = parser.parse_args(argv)
    train_and_evaluate(
        data_root=args.data_root,
        variant=args.variant,
        model_name_or_path=args.model,
        output_dir=form_directory(args.output_dir, args.input_form),
        input_form=args.input_form,
        device=args.device,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        epochs=2,
        learning_rate=6e-6,
        weight_decay=0.01,
        warmup_ratio=0.06,
        n_splits=5,
        split_seed=42,
        split=args.split,
        budgets=(1, 5, 10, 20, 50, 100),
        grouping_seeds=(42, 43, 44),
    )


if __name__ == "__main__":
    main()
