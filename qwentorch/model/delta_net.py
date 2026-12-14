"""
Use Gated DeltaNet to update a recurrent state as the decoder processes each token.
"""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import GatedRMSNorm, activation, projection


@dataclass(frozen=True)
class DeltaInputsType:
    query: Tensor
    key: Tensor
    value: Tensor
    log_retention: Tensor
    write_rate: Tensor


def unit_length(vectors: Tensor) -> Tensor:
    values = vectors.float()
    return values * torch.rsqrt(values.square().sum(dim=-1, keepdim=True) + 1e-6)


def gated_delta_rule(query: Tensor, key: Tensor, value: Tensor, retention: Tensor, write_rate: Tensor) -> Tensor:
    """
    Update one key-to-value matrix per batch item and value head, one token at a time.

    Queries, keys, and values have shape [batch, length, heads, width]. The retention
    and write rate tensors each have shape [batch, length, value_heads].
    """
    if query.shape != key.shape or key.ndim != 4 or value.ndim != 4 or key.shape[:2] != value.shape[:2]:
        raise ValueError("Queries, keys, and values must share batch and sequence dimensions, with matching queries and keys.")
    batch, length, key_heads, key_width = key.shape
    value_heads, value_width = value.shape[-2:]
    if min(length, key_width, value_width) == 0:
        raise ValueError("Sequence length and head widths must be positive.")
    if key_heads == 0 or value_heads == 0 or value_heads % key_heads:
        raise ValueError("The value head count must be a positive multiple of the key head count.")
    if retention.shape != value.shape[:-1] or write_rate.shape != retention.shape:
        raise ValueError("Expected a retention and write rate per token and value head.")

    # Each query and key is shared by a consecutive group of value heads.
    group_size = value_heads // key_heads
    queries = unit_length(query).repeat_interleave(group_size, dim=2) / sqrt(key_width)
    keys = unit_length(key).repeat_interleave(group_size, dim=2)
    state = value.new_zeros((batch, value_heads, key_width, value_width), dtype=torch.float32)

    outputs = []
    steps = zip(
        queries.unbind(1),
        keys.unbind(1),
        value.float().unbind(1),
        retention.float().unbind(1),
        write_rate.float().unbind(1),
        strict=True,
    )
    for current_query, current_key, target, keep, rate in steps:
        state = state * keep[..., None, None]
        # Correct only the part of the target that the decayed state failed to predict.
        prediction = (state * current_key.unsqueeze(-1)).sum(dim=-2)
        correction = (target - prediction) * rate.unsqueeze(-1)
        state = state + current_key.unsqueeze(-1) * correction.unsqueeze(-2)
        outputs.append((state * current_query.unsqueeze(-1)).sum(dim=-2))
    return torch.stack(outputs, dim=1).to(query.dtype)


class GatedDeltaNet(nn.Module):
    """
    Map [batch, length, hidden_size] to a block update of the same shape.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.key_shape = (config.linear_num_key_heads, config.linear_key_head_dim)
        self.value_shape = (config.linear_num_value_heads, config.linear_value_head_dim)
        key_width = config.linear_num_key_heads * config.linear_key_head_dim
        value_width = config.linear_num_value_heads * config.linear_value_head_dim
        self.split_sizes = (key_width, key_width, value_width)
        channels = sum(self.split_sizes)

        self.qkv = projection(config.hidden_size, channels, config)
        self.convolution = nn.Conv1d(channels, channels, config.linear_conv_kernel_dim, groups=channels, bias=False)
        nn.init.normal_(self.convolution.weight, std=config.initializer_range)
        self.activation = activation(config.hidden_act)

        self.write_gate = projection(config.hidden_size, config.linear_num_value_heads, config)
        self.time_step = projection(config.hidden_size, config.linear_num_value_heads, config)
        self.time_bias = nn.Parameter(torch.ones(config.linear_num_value_heads))
        self.log_decay_rate = nn.Parameter(torch.empty(config.linear_num_value_heads).uniform_(0.01, 16).log())

        self.output_gate = projection(config.hidden_size, value_width, config)
        self.norm = GatedRMSNorm(config)
        self.output = projection(value_width, config.hidden_size, config)

    def project(self, inputs: Tensor) -> DeltaInputsType:
        """
        Project already masked inputs. Keep log retention available before exponentiation.
        """
        # Only the query, key, and value paths see the causal convolution.
        channels = self.qkv(inputs).transpose(1, 2)
        padded = functional.pad(channels, (self.convolution.kernel_size[0] - 1, 0))
        filtered = self.activation(self.convolution(padded)).transpose(1, 2)
        query, key, value = filtered.split(self.split_sizes, dim=-1)

        # Positive time steps and decay rates keep the retention factor between zero and one.
        elapsed = functional.softplus(self.time_step(inputs).float() + self.time_bias.float())
        return DeltaInputsType(
            query.unflatten(-1, self.key_shape),
            key.unflatten(-1, self.key_shape),
            value.unflatten(-1, self.value_shape),
            -self.log_decay_rate.float().exp() * elapsed,
            self.write_gate(inputs).sigmoid(),
        )

    def forward(self, inputs: Tensor, *, attention_mask: Tensor | None = None) -> Tensor:
        if inputs.ndim != 3 or inputs.shape[1] == 0 or inputs.shape[-1] != self.qkv.in_features:
            raise ValueError(f"Expected a nonempty sequence of shape [batch, length, {self.qkv.in_features}].")
        if attention_mask is not None:
            if attention_mask.shape != inputs.shape[:2]:
                raise ValueError("Expected an attention mask of shape [batch, length].")
            inputs = inputs.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)

        terms = self.project(inputs)
        output = gated_delta_rule(terms.query, terms.key, terms.value, terms.log_retention.exp(), terms.write_rate)
        gate = self.output_gate(inputs).unflatten(-1, self.value_shape)
        return self.output(self.norm(output, gate).flatten(-2))
