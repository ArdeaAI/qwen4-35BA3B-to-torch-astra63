from dataclasses import replace
from math import sqrt

import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG
from qwentorch.model.delta_net import GatedDeltaNet, gated_delta_rule


def test_delta_rule_corrects_the_decayed_prediction_before_reading() -> None:
    # Each key serves two consecutive value heads. The second query points against its key.
    key = torch.tensor([[3.0, 4.0], [4.0, -3.0]]).expand(1, 3, 2, 2)
    query = torch.tensor([[3.0, 4.0], [-4.0, 3.0]]).expand_as(key)
    values = torch.tensor([4.0, 6.0, 8.0]).view(1, 3, 1, 1).expand(1, 3, 4, 1)
    retention = torch.tensor([1.0, 0.5, 0.25]).view(1, 3, 1).expand(1, 3, 4)
    write_rate = torch.tensor([0.5, 0.5, 0.0]).view(1, 3, 1).expand_as(retention)

    output = gated_delta_rule(query, key, values, retention, write_rate)

    # Write half of 4. Then keep 1 and add half of (6 - 1). Finally decay without writing.
    expected = torch.tensor([2.0, 3.5, 0.875]).view(1, 3, 1, 1) / sqrt(2)
    assert_close(output, expected * torch.tensor([1, 1, -1, -1]).view(1, 1, 4, 1))


def test_delta_rule_rejects_empty_head_dimensions() -> None:
    empty = torch.empty(1, 1, 1, 0)
    gate = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="width"):
        gated_delta_rule(empty, empty, gate.unsqueeze(-1), gate, gate)


def test_delta_net_is_causal_and_ignores_left_padding() -> None:
    config = TINY_CONFIG.text_config
    layer = GatedDeltaNet(config)
    inputs = torch.randn(2, 9, config.hidden_size)
    output = layer(inputs)
    assert output.shape == inputs.shape
    assert_close(output[:, :5], layer(inputs[:, :5]))

    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[0, :3] = False
    padded = layer(inputs, attention_mask=mask)
    assert_close(padded[0:1, 3:], layer(inputs[0:1, 3:]))
    assert_close(padded[1], output[1])
    assert torch.count_nonzero(padded[0, :3]) == 0
    with pytest.raises(ValueError, match="mask"):
        layer(inputs, attention_mask=mask[:, :-1])


def test_gradients_reach_beyond_the_convolution_window() -> None:
    config = replace(TINY_CONFIG.text_config, linear_key_head_dim=6, linear_value_head_dim=8)
    layer = GatedDeltaNet(config)
    inputs = torch.randn(2, config.linear_conv_kernel_dim + 3, config.hidden_size, requires_grad=True)
    layer(inputs)[:, -1].square().mean().backward()
    assert inputs.grad is not None
    assert torch.count_nonzero(inputs.grad[:, 0]) > 0
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name


def test_full_delta_net_shapes_without_allocating_weights() -> None:
    with torch.device("meta"):
        layer = GatedDeltaNet(FULL_CONFIG.text_config)
        assert layer.qkv.weight.shape == (8192, 2048)
        assert layer.convolution.weight.shape == (8192, 1, 4)
        assert layer.output_gate.weight.shape == (4096, 2048)
        assert layer.time_step.weight.shape == layer.write_gate.weight.shape == (32, 2048)
        assert layer.output.weight.shape == (2048, 4096)
        assert layer(torch.empty(1, 5, 2048)).shape == (1, 5, 2048)
