from dataclasses import replace
from math import log

import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG
from qwentorch.model.experts import MixtureOfExperts


def test_router_renormalizes_selected_experts_per_token() -> None:
    config = replace(TINY_CONFIG.text_config, num_experts=3)
    layer = MixtureOfExperts(config)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[:, 0] = torch.tensor([log(6), log(3), 0])
    inputs = torch.zeros(1, 2, config.hidden_size)
    inputs[0, :, 0] = torch.tensor([1, -1])

    selected, weights = layer.route(inputs)
    assert_close(selected, torch.tensor([[[0, 1], [2, 1]]]))
    assert_close(weights, torch.tensor([[[2 / 3, 1 / 3], [3 / 4, 1 / 4]]]))


@pytest.mark.parametrize("width", [32, 5])
def test_shared_expert_has_its_own_gate_outside_the_routing_budget(width: int) -> None:
    config = replace(TINY_CONFIG.text_config, num_experts=3, moe_intermediate_size=width, shared_expert_intermediate_size=5)
    layer = MixtureOfExperts(config)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.router.weight[:, 0] = torch.tensor([log(6), log(3), 0])
        layer.gate_up[:, 0, 0] = 1
        layer.gate_up[:, config.moe_intermediate_size, 0] = 1
        layer.down[:, 0, 0] = torch.tensor([3, 6, 100])
        layer.shared_gate.weight[0, 0] = 1
        layer.shared_up.weight[0, 0] = 2
        layer.shared_down.weight[0, 0] = 4
        layer.shared_scale.weight[0, 0] = log(3)

    inputs = torch.zeros(1, 1, config.hidden_size)
    inputs[..., 0] = 1
    # In units of SiLU(1), the routed experts give 2/3 * 3 + 1/3 * 6 and the shared expert gives 3/4 * 8.
    expected = inputs * (10 * torch.tensor(1.0).sigmoid())
    assert_close(layer(inputs), expected)


def test_only_selected_experts_receive_gradients() -> None:
    config = TINY_CONFIG.text_config
    layer = MixtureOfExperts(config)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[1, 0] = 2
        layer.router.weight[5, 0] = 1
    inputs = torch.ones(2, 3, config.hidden_size, requires_grad=True)
    layer(inputs).square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    for bank in (layer.gate_up, layer.down):
        assert bank.grad is not None
        active = bank.grad.flatten(1).ne(0).any(dim=1).nonzero().flatten()
        assert_close(active, torch.tensor([1, 5]))


def test_routing_preserves_token_order_across_batches() -> None:
    config = TINY_CONFIG.text_config
    layer = MixtureOfExperts(config)
    inputs = torch.randn(5, 2, config.hidden_size).transpose(0, 1)
    batch = layer(inputs)
    assert batch.shape == inputs.shape
    for row in range(2):
        assert_close(batch[row : row + 1, 2:3], layer(inputs[row : row + 1, 2:3]))
    with pytest.raises(ValueError, match="shape"):
        layer(inputs[:, :, :-1])


def test_full_expert_shapes_without_allocating_weights() -> None:
    config = FULL_CONFIG.text_config
    with torch.device("meta"):
        layer = MixtureOfExperts(config)
        assert layer.router.weight.shape == (256, 2048)
        assert layer.gate_up.shape == (256, 1024, 2048)
        assert layer.down.shape == (256, 2048, 512)
        assert layer.shared_gate.weight.shape == layer.shared_up.weight.shape == (512, 2048)
        assert layer.shared_down.weight.shape == (2048, 512)
        assert layer.shared_scale.weight.shape == (1, 2048)
        inputs = torch.empty(1, 7, 2048)
        assert layer.route(inputs)[0].shape == (1, 7, 8)
        assert layer(inputs).shape == inputs.shape
