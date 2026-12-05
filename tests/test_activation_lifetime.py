"""Raw activations are batch-local; READER never requests a KV cache."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from llm_api_provenance.data.records import ResponseRecord
from llm_api_provenance.features.dct import encode_padded_trajectories
from llm_api_provenance.methods.reader import ProxyConfig, ProxyReader


@pytest.mark.parametrize("model_type", ["llama", "mistral3", "gemma4_unified"])
def test_forward_disables_kv_cache(model_type):
    reader = object.__new__(ProxyReader)
    reader.model_type = model_type
    for hidden_states in (False, True):
        assert (
            reader._forward_kwargs(output_hidden_states=hidden_states)["use_cache"]
            is False
        )


def test_layer_scan_releases_raw_activations_before_yielding():
    references = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return Inputs(
                input_ids=torch.ones((len(texts), 2), dtype=torch.long),
                attention_mask=torch.ones((len(texts), 2), dtype=torch.long),
            )

    class Model:
        def __call__(self, **kwargs):
            assert kwargs["use_cache"] is False
            states = tuple(torch.ones((1, 2, 4)) * (i + 1) for i in range(3))
            references.extend(weakref.ref(state) for state in states)
            return SimpleNamespace(hidden_states=states)

    reader = object.__new__(ProxyReader)
    reader.config = ProxyConfig("stub", 1, input_form="r", batch_size=1)
    reader.model_type = "llama"
    reader.input_device = torch.device("cpu")
    reader.tokenizer = Tokenizer()
    reader.model = Model()
    chunks = reader.iter_layerwise_features(
        [ResponseRecord("id", "query", "answer", "a", "a")]
    )
    chunk = next(chunks)
    gc.collect()
    assert all(reference() is None for reference in references)
    assert chunk.features.shape == (3, 3, 1, 4)
    np.testing.assert_array_equal(chunk.features[:, 0, 0, 0], [1, 2, 3])
    chunks.close()


@pytest.mark.parametrize("temporal", [False, True])
def test_selected_activations_do_not_survive_between_batches(temporal):
    references = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return Inputs(
                input_ids=torch.ones((1, 2), dtype=torch.long),
                attention_mask=torch.ones((1, 2), dtype=torch.long),
            )

    def selected(inputs):
        assert all(reference() is None for reference in references)
        hidden = torch.ones((1, 2, 4))
        references.append(weakref.ref(hidden))
        return hidden

    reader = object.__new__(ProxyReader)
    reader.config = ProxyConfig("stub", 1, input_form="r", batch_size=1)
    reader.input_device = torch.device("cpu")
    reader.tokenizer = Tokenizer()
    reader._selected_hidden = selected
    records = [ResponseRecord(str(i), "query", "answer", "a", "a") for i in range(2)]
    if temporal:
        batch, _ = reader.extract_temporal_controls(records, n_modes=2)
    else:
        batch = reader.extract(records)
    assert batch.features.shape == (2, 2, 4)
    assert len(references) == 2 and all(reference() is None for reference in references)


@pytest.mark.parametrize("mode", ["extract", "temporal", "layerwise"])
def test_forward_stops_at_the_response_window(mode):
    widths = []
    tokens = torch.arange(12).reshape(2, 6)

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
            return Inputs(input_ids=tokens, attention_mask=mask)

    def causal(input_ids):
        # Each state depends only on the tokens up to its position.
        return input_ids.cumsum(dim=1)[..., None].float().expand(-1, -1, 4)

    def selected(inputs):
        widths.append(tuple(inputs["input_ids"].shape))
        return causal(inputs["input_ids"])

    class Model:
        def __call__(self, input_ids, **kwargs):
            widths.append(tuple(input_ids.shape))
            return SimpleNamespace(hidden_states=(causal(input_ids),))

    def run(limit):
        reader = object.__new__(ProxyReader)
        reader.config = ProxyConfig(
            "stub", 1, input_form="r", batch_size=2, max_response_tokens=limit
        )
        reader.model_type = "llama"
        reader.input_device = torch.device("cpu")
        reader.tokenizer = Tokenizer()
        reader.model = Model()
        reader._selected_hidden = selected
        records = [ResponseRecord(str(i), "query", "answer", "a", "a") for i in "ab"]
        if mode == "extract":
            return reader.extract(records).features
        if mode == "temporal":
            return reader.extract_temporal_controls(records, n_modes=2)[0].features
        return next(reader.iter_layerwise_features(records)).features[0, 1:3]

    limited = run(2)
    assert widths == [(2, 2)]
    full = run(None)
    assert widths == [(2, 2), (2, 6)]
    # The window of two tokens reads the same states on the full-width batch.
    expected = encode_padded_trajectories(
        causal(tokens), torch.zeros(2, dtype=torch.long), torch.full((2,), 2), n_modes=2
    ).numpy()
    if mode == "layerwise":
        expected = expected.transpose(1, 0, 2)
    np.testing.assert_allclose(limited, expected, rtol=1e-3)
    assert not np.allclose(limited, full)
