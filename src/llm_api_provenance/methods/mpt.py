"""MPT response-panel similarity for model relationship evaluation."""

from collections.abc import Sequence

from llm_api_provenance.methods.pairwise import exact_match_rate, first_nonspace_token


def similarity(left: Sequence[str], right: Sequence[str]) -> float:
    return exact_match_rate(left, right, transform=first_nonspace_token)
