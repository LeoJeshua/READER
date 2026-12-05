"""Resolve diagnostic workflows from the same method presets as configured runs."""

from pathlib import Path
from typing import Any

import yaml

from llm_api_provenance.framework.config import load_config_mapping
from llm_api_provenance.framework.options import layer_for
from llm_api_provenance.inputs import normalize_input_form


def load_proxy(config_path: Path, tag: str, input_form: str) -> dict[str, Any]:
    catalog = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for row in catalog["models"]:
        if row["tag"] != tag:
            continue
        preset = load_config_mapping(config_path.parent / row["config"])
        options = dict(preset["method_options"])
        form = normalize_input_form(input_form)
        options["layer"] = layer_for(options["layer"], form)
        return {
            **row,
            **options,
            "model": options["model_name_or_path"],
            "input_form": form,
        }
    raise ValueError(f"unknown proxy tag: {tag}")
