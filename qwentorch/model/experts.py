"""
Route each token to selected experts and combine their outputs with the shared expert's output.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import activation, projection


def _expert_projection(tokens: Tensor, weights: Tensor, ends: Tensor) -> Tensor:
    """
    Apply one weight matrix per contiguous group, including groups with no tokens.
    """
    # PyTorch's grouped multiply needs 16-byte row alignment in both forward and backward.
    alignment = 16 // weights.element_size()
    if weights.size(1) % alignment == 0 and weights.size(2) % alignment == 0:
        return functional.grouped_mm(tokens, weights.transpose(1, 2), offs=ends)

    groups = torch.tensor_split(tokens, ends[:-1].to(device="cpu", dtype=torch.long))
    return torch.cat([functional.linear(group, weight) for group, weight in zip(groups, weights.unbind(), strict=True)])


class MixtureOfExperts(nn.Module):
    """
    Apply the highest-scoring SwiGLU experts and an independently gated shared expert to each token.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        width = config.hidden_size
        intermediate = config.moe_intermediate_size
        shared = config.shared_expert_intermediate_size
        self.top_k = config.num_experts_per_tok
        self.router = projection(width, config.num_experts, config)
        self.activation = activation(config.hidden_act)

        # Each slice holds one expert's weights. Its gate and up projections share the same input.
        self.gate_up = nn.Parameter(torch.empty(config.num_experts, 2 * intermediate, width))
        self.down = nn.Parameter(torch.empty(config.num_experts, width, intermediate))
        nn.init.normal_(self.gate_up, std=config.initializer_range)
        nn.init.normal_(self.down, std=config.initializer_range)

        self.shared_gate = projection(width, shared, config)
        self.shared_up = projection(width, shared, config)
        self.shared_down = projection(shared, width, config)
        self.shared_scale = projection(width, 1, config)

    def route(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """
        Return expert IDs and their normalized weights for each token.
        """
        logits = self.router(inputs)
        probabilities = logits.softmax(dim=-1, dtype=torch.float32)
        weights, selected = probabilities.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return selected, weights.to(logits.dtype)

    def _routed_output(self, tokens: Tensor) -> Tensor:
        selected, weights = self.route(tokens)
        # Sorting the assignments places each expert's tokens in a contiguous range.
        # The end offsets repeat when an expert receives no tokens.
        expert_ids, order = selected.flatten().sort()
        experts = torch.arange(self.router.out_features, device=tokens.device)
        ends = torch.searchsorted(expert_ids, experts, right=True, out_int32=True)
        token_ids = order // self.top_k
        grouped = tokens[token_ids]

        gate_up = _expert_projection(grouped, self.gate_up, ends)
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = self.activation(gate) * up
        updates = _expert_projection(hidden, self.down, ends)

        # Each token occurs top_k times. Add its weighted contributions back in token order.
        weighted = updates * weights.flatten()[order, None]
        return weighted.new_zeros(tokens.shape).index_add(0, token_ids, weighted)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3 or inputs.size(1) == 0 or inputs.size(2) != self.router.in_features:
            raise ValueError(f"Expected a nonempty sequence of shape [batch, length, {self.router.in_features}].")
        tokens = inputs.flatten(0, 1)
        routed = self._routed_output(tokens)
        shared = self.shared_down(self.activation(self.shared_gate(tokens)) * self.shared_up(tokens))
        combined = routed + self.shared_scale(tokens).sigmoid() * shared
        return combined.reshape_as(inputs)
