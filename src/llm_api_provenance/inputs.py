"""Shared input-form vocabulary and provenance for model inputs and artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

INPUT_FORMS = ("ur", "r")
# The paper reads the user query together with the response.
DEFAULT_INPUT_FORM = "ur"


def normalize_input_form(value: str) -> str:
    if value not in INPUT_FORMS:
        raise ValueError(f"unknown input form {value!r}; choose ur or r")
    return value


def format_input(prompt: str, response: str, input_form: str) -> str:
    if normalize_input_form(input_form) == "r":
        return response
    return f"Prompt:\n{prompt}\n\nResponse:\n{response}"


def add_input_form_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input-form",
        dest="input_form",
        type=normalize_input_form,
        choices=INPUT_FORMS,
        default=DEFAULT_INPUT_FORM,
        help="ur: user query and response (default); r: response only",
    )


def metadata_input_form(metadata: Mapping[str, Any]) -> str | None:
    value = metadata.get("input_form")
    return None if value is None else normalize_input_form(value)


def require_input_form(metadata: Mapping[str, Any], expected: str) -> None:
    actual = metadata_input_form(metadata)
    if actual != normalize_input_form(expected):
        raise ValueError(f"artifact input form {actual!r} does not match {expected!r}")
