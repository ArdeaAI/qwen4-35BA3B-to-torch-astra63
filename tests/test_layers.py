import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.layers import GatedResidual, GatedRMSNorm, RMSNorm, RotaryEmbedding, activation, apply_rotary, inject_residual


def test_grouped_rms_norm_scales_each_stream_independently() -> None:
    norm = RMSNorm(4, group_size=2)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.0, 0.5, -1.0, 1.0]))
    inputs = torch.tensor([[3.0, 4.0, 0.0, 1000.0]], dtype=torch.float16)
    expected = torch.tensor([[3 / 12.5**0.5, 6 / 12.5**0.5, 0, 2 * 2**0.5]], dtype=inputs.dtype)
    assert_close(norm(inputs), expected)
    with pytest.raises(ValueError, match="group_size"):
        RMSNorm(4, group_size=3)


def test_gated_norm_applies_the_output_gate_after_normalization() -> None:
    config = TINY_CONFIG.text_config
    norm = GatedRMSNorm(config)
    inputs = torch.ones(2, config.linear_value_head_dim)
    gate = torch.linspace(-2, 2, inputs.numel()).reshape_as(inputs)
    assert_close(norm(inputs, gate), gate.sigmoid() / (1 + config.rms_norm_eps) ** 0.5)
    assert_close(activation(config.hidden_act)(gate), gate * gate.sigmoid())
    assert_close(activation(TINY_CONFIG.vision_config.hidden_act)(gate), torch.nn.functional.gelu(gate, approximate="tanh"))
    with pytest.raises(ValueError, match="unknown"):
        activation("unknown")


def test_rotary_positions_interleave_axes_and_leave_the_rest_of_the_head_alone() -> None:
    config = TINY_CONFIG.text_config
    rotary = RotaryEmbedding(config)
    positions = torch.tensor([[[1]], [[2]], [[3]]])
    cosine, sine = rotary(positions)
    angles = torch.tensor([1, 2, 3, 1]) / config.rope_theta ** (torch.arange(4) / 4)
    assert_close(cosine[0, 0], angles.cos().repeat(2))
    assert_close(sine[0, 0], angles.sin().repeat(2))

    heads = torch.arange(1, 17, dtype=torch.float32).view(1, 1, 1, 16)
    result = apply_rotary(heads, cosine, sine)
    first, second = heads[..., :4], heads[..., 4:8]
    assert_close(result[..., :4], first * angles.cos() - second * angles.sin())
    assert_close(result[..., 4:8], second * angles.cos() + first * angles.sin())
    assert_close(result[..., 8:], heads[..., 8:])

    text_positions = torch.arange(5).expand(2, -1)
    assert_close(rotary(text_positions), rotary(text_positions.expand(3, -1, -1)))


def test_gated_residual_mixes_then_injects_into_unmodified_streams() -> None:
    config = TINY_CONFIG.text_config
    residual = GatedResidual(config)
    assert residual.inject_gate is not None
    with torch.no_grad():
        residual.mix_up.weight.zero_()
        residual.inject_gate.weight.zero_()
    streams = torch.arange(1, 5, dtype=torch.float32).view(1, 1, 4, 1).expand(-1, -1, -1, config.hidden_size).flatten(-2)
    mixed, weights = residual(streams)
    assert_close(mixed, torch.full_like(mixed, 0.5))
    assert_close(weights, torch.ones(1, 1, 4))
    assert_close(inject_residual(streams, mixed, weights), streams + 0.5)

    final = GatedResidual(config, final=True)
    readout, weights = final(streams)
    assert weights is None
    assert readout.shape == (1, 1, config.hidden_size)
