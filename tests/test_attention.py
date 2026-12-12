from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.attention import QwenSparseAttention, SparseAttentionIndexer
from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG
from qwentorch.model.layers import RotaryEmbedding


def test_indexer_maps_ranked_blocks_back_to_original_token_positions() -> None:
    config = replace(TINY_CONFIG.text_config, indexer_compress_ratio=2, indexer_budget=2)
    indexer = SparseAttentionIndexer(config)
    # Read a query and key into the last, non-rotating coordinate of their heads.
    with torch.no_grad():
        weights = indexer.query_key.weight.zero_().view(-1, config.indexer_head_dim, config.hidden_size)
        weights[0, -1, 0] = 1
        weights[-1, -1, 1] = 1
    inputs = torch.zeros(1, 7, config.hidden_size)
    inputs[..., 0] = 1
    inputs[..., 1] = torch.tensor([100, 2, -4, 100, -1, 5, 0])
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 1]])
    positions = RotaryEmbedding(config)(torch.arange(7).unsqueeze(0))

    selected = indexer(inputs, positions, attention_mask=mask)
    # The second block wins only after both its tokens are available.
    expected = [[-1, -1, -1], [-1, -1, 1], [1, 2, -1], [-1, -1, -1], [1, 2, 4], [4, 5, -1], [4, 5, 6]]
    assert_close(selected[0], torch.tensor(expected))


def test_tied_blocks_keep_the_earliest_tokens_and_the_unfinished_tail() -> None:
    config = TINY_CONFIG.text_config
    inputs = torch.zeros(1, 36, config.hidden_size)
    positions = RotaryEmbedding(config)(torch.arange(36).unsqueeze(0))
    selected = SparseAttentionIndexer(config)(inputs, positions)
    assert_close(selected[0, 34], torch.arange(35))
    assert_close(selected[0, 35, :32], torch.arange(32))
    assert (selected[0, 35, 32:] == -1).all()


def test_attention_reads_only_selected_values_and_applies_the_output_gate() -> None:
    config = replace(TINY_CONFIG.text_config, indexer_budget=4)
    layer = QwenSparseAttention(config)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.value.weight[0, 0] = 1
        layer.output.weight[0, 0] = 1
    inputs = torch.zeros(1, 9, config.hidden_size)
    inputs[0, :, 0] = torch.tensor([1, 2, 3, 4, 100, 100, 100, 100, 10])
    positions = RotaryEmbedding(config)(torch.arange(9).unsqueeze(0))
    # Zero queries give uniform attention. The sigmoid output gate halves the mean.
    output = layer(inputs, positions)
    assert_close(output[0, -1, 0], torch.tensor(2.0))
    assert_close(output[0, 7, 0], torch.tensor(1.25))


def test_sparse_attention_is_causal_and_handles_fully_masked_rows() -> None:
    config = TINY_CONFIG.text_config
    layer = QwenSparseAttention(config)
    rotary = RotaryEmbedding(config)
    inputs = torch.randn(2, 45, config.hidden_size)
    mask = torch.zeros(2, 45, dtype=torch.bool)
    mask[0, 3:] = True
    positions = rotary(mask.long().cumsum(1) - 1)
    output = layer(inputs, positions, attention_mask=mask)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[~mask]) == 0
    for length in (1, 35, 38):
        prefix = inputs[:1, 3 : 3 + length]
        assert_close(output[:1, 3 : 3 + length], layer(prefix, rotary(torch.arange(length).unsqueeze(0))))
    with pytest.raises(ValueError, match="mask"):
        layer(inputs, positions, attention_mask=mask[:, :-1])


def test_gradients_flow_through_attention_but_not_discrete_selection() -> None:
    config = replace(TINY_CONFIG.text_config, num_key_value_heads=2, attention_bias=True)
    layer = QwenSparseAttention(config)
    assert layer.query_gate.bias is not None and layer.indexer.query_key.bias is None
    inputs = torch.randn(2, 41, config.hidden_size, requires_grad=True)
    positions = RotaryEmbedding(config)(torch.arange(41).unsqueeze(0))
    layer(inputs, positions).square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    for name, parameter in layer.named_parameters():
        if name.startswith("indexer."):
            assert parameter.grad is None
        else:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


def test_full_attention_shapes_without_allocating_weights() -> None:
    config = FULL_CONFIG.text_config
    with torch.device("meta"):
        layer = QwenSparseAttention(config)
        assert layer.indexer.query_key.weight.shape == (640, 2048)
        assert layer.query_gate.weight.shape == (8192, 2048)
        assert layer.key.weight.shape == layer.value.weight.shape == (512, 2048)
        assert layer.output.weight.shape == (2048, 4096)
        positions = RotaryEmbedding(config)(torch.arange(9).unsqueeze(0))
        assert layer(torch.empty(1, 9, 2048), positions).shape == (1, 9, 2048)
