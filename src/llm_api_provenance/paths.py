"""Form-specific locations for generated artifacts."""

from pathlib import Path

from llm_api_provenance.inputs import INPUT_FORMS, normalize_input_form

OUTPUT_ROOT = Path("private/outputs")
CACHE_ROOT = Path("private/cache")


def form_directory(root: Path, input_form: str) -> Path:
    form = normalize_input_form(input_form)
    if root.name in INPUT_FORMS:
        if root.name != form:
            raise ValueError(
                f"output directory {root} conflicts with input form {form}"
            )
        return root
    return root / form


def form_file(path: Path, input_form: str) -> Path:
    return form_directory(path.parent, input_form) / path.name


def run_directory(
    root: Path,
    *,
    dataset: str,
    variant: str | None,
    task: str,
    mode: str,
    method: str,
    name: str,
    input_form: str,
) -> Path:
    path = root / dataset
    if variant:
        path /= variant
    return path / task / mode / method / name / normalize_input_form(input_form)
