"""Metrics for the deployment-shift evaluations on READER-Bench-Shift.

Every function takes class log probabilities of a frozen enrollment probe.
No retraining or calibration happens here.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# Training mixtures: Agent prompt folds used, plus domains added in full.
# Every mixture has 400 training responses per source; fold 0 is the test split.
TRAINING_REGIMES: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    "agent400": ((1, 2, 3, 4), ()),
    "agent300_medical100": ((1, 2, 3), ("medical",)),
    "agent300_physics100": ((1, 2, 3), ("physics",)),
    "agent200_medical100_physics100": ((1, 2), ("medical", "physics")),
}
ROLLOUT_TURNS = (1, 2, 3, 4, 5)


def _check(logp: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logp = np.asarray(logp, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if logp.ndim != 2 or targets.shape != (len(logp),):
        raise ValueError("expected one class-log-probability row per response")
    if (
        not np.isfinite(logp).all()
        or targets.min() < 0
        or targets.max() >= logp.shape[1]
    ):
        raise ValueError("invalid class scores or labels")
    return logp, targets


def accuracy_at_1(logp: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Source classification of individual responses."""
    logp, targets = _check(logp, targets)
    predictions = logp.argmax(axis=1)
    classes = np.arange(logp.shape[1])
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(
                targets, predictions, labels=classes, average="macro", zero_division=0
            )
        ),
    }


def accuracy_at_100(
    logp: np.ndarray, targets: np.ndarray, prompt_ids: np.ndarray
) -> dict[str, float]:
    """Sum the 100 class log probabilities of each source in one condition."""
    logp, targets = _check(logp, targets)
    prompt_ids = np.asarray(prompt_ids)
    if prompt_ids.shape != (len(targets),):
        raise ValueError("prompt IDs must align with responses")
    classes = np.arange(logp.shape[1])
    chosen = []
    for source in classes:
        mask = targets == source
        if mask.sum() != 100 or len(np.unique(prompt_ids[mask])) != 100:
            raise ValueError("expected 100 distinct prompts for each source")
        chosen.append(int(logp[mask].sum(axis=0).argmax()))
    return {
        "accuracy": float(accuracy_score(classes, chosen)),
        "macro_f1": float(
            f1_score(classes, chosen, labels=classes, average="macro", zero_division=0)
        ),
    }


def conversation_prefix_accuracy(
    turn_logp: np.ndarray, targets: np.ndarray
) -> dict[str, dict[str, float]]:
    """Score each rollout turn and the evidence accumulated up to it.

    ``turn_logp`` has shape (conversations, 5 turns, classes); the source and
    conversation order are identical for every turn.
    """
    turn_logp = np.asarray(turn_logp, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if (
        turn_logp.ndim != 3
        or turn_logp.shape[1] != len(ROLLOUT_TURNS)
        or len(targets) != len(turn_logp)
    ):
        raise ValueError("expected five aligned turns per conversation")
    result = {}
    for turn in ROLLOUT_TURNS:
        current = accuracy_at_1(turn_logp[:, turn - 1], targets)
        cumulative = accuracy_at_1(turn_logp[:, :turn].sum(axis=1), targets)
        result[str(turn)] = {
            "current": current["accuracy"],
            "within_conversation": cumulative["accuracy"],
        }
    return result
