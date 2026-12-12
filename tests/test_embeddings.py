import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG
from qwentorch.model.embeddings import NGramEmbedding, PerLayerEmbedding, token_embedding
from qwentorch.model.layers import GatedResidual, inject_residual


def test_ngram_layer_numbers_are_one_based_and_must_be_configured() -> None:
    with pytest.raises(ValueError, match="layer_id"):
        NGramEmbedding(TINY_CONFIG.text_config, layer_id=1)


def test_ngram_indices_match_the_seeded_hash_and_reset_after_eos() -> None:
    config = TINY_CONFIG.text_config
    embedding = NGramEmbedding(config, layer_id=2)
    tokens = torch.tensor([[1, 2, 3, config.eos_token_id, 4, 5]])
    # Two bigram heads followed by two trigram heads, each with its own prime-sized table.
    expected = torch.tensor(
        [
            [194, 1989, 2099, 3308],
            [858, 1577, 2622, 3863],
            [425, 1894, 2911, 3860],
            [844, 1385, 3029, 3790],
            [638, 1465, 3100, 3349],
            [838, 1393, 2152, 3600],
        ]
    )
    assert_close(embedding.hash_ids(tokens)[0], expected)
    assert_close(embedding(tokens)[:, 4:], embedding(tokens[:, 4:]))


def test_per_layer_embedding_is_causal_and_ignores_left_padding() -> None:
    config = TINY_CONFIG.text_config
    layer = PerLayerEmbedding(config, layer_id=2)
    tokens = torch.arange(24).view(2, 12)
    streams = torch.randn(2, 12, config.hc_count * config.hidden_size)
    output = layer(streams, tokens)
    assert output.shape == streams.shape
    assert_close(output[:, :5], layer(streams[:, :5], tokens[:, :5]))

    mask = torch.ones_like(tokens, dtype=torch.bool)
    mask[:, :3] = False
    padded = layer(streams, tokens, attention_mask=mask)
    assert_close(padded[:, 3:], layer(streams[:, 3:], tokens[:, 3:]))
    assert torch.count_nonzero(padded[:, :3]) == 0


def test_gradients_reach_token_and_ngram_tables_through_residual_streams() -> None:
    config = TINY_CONFIG.text_config
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    lookup = token_embedding(config)
    layer = PerLayerEmbedding(config, layer_id=2)
    residual = GatedResidual(config)
    streams = lookup(tokens).repeat(1, 1, config.hc_count)
    streams = streams + layer(streams, tokens)
    mixed, gates = residual(streams)
    updated = inject_residual(streams, mixed, gates)
    updated.square().mean().backward()
    for module in (lookup, layer, residual):
        for parameter in module.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0


def test_full_embedding_shapes_without_allocating_weights() -> None:
    config = FULL_CONFIG.text_config
    with torch.device("meta"):
        assert token_embedding(config).weight.shape == (248_320, 2048)
        layer = PerLayerEmbedding(config, layer_id=2)
        assert layer.embedding.table.weight.shape == (160_003_584, 128)
        assert layer.convolution.weight.shape == (8192, 1, 4)
