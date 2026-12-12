"""
Provide normalization, activations, rotary position embeddings, and gated residual connections.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.config import TextConfigType


def activation(name: str) -> nn.Module:
    match name:
        case "silu":
            return nn.SiLU()
        case "sigmoid":
            return nn.Sigmoid()
        case "gelu_pytorch_tanh":
            return nn.GELU(approximate="tanh")
        case _:
            raise ValueError(f"Unsupported activation {name!r}.")


def projection(input_width: int, output_width: int, config: TextConfigType, *, bias: bool = False) -> nn.Linear:
    """
    Create a text projection with Qwen's weight initialization.
    """
    layer = nn.Linear(input_width, output_width, bias=bias)
    nn.init.normal_(layer.weight, std=config.initializer_range)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def _unit_rms(inputs: Tensor, eps: float) -> Tensor:
    # Squaring even a moderate activation can overflow float16.
    values = inputs.float()
    return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    """
    Normalize each group independently with a learned offset from unit scale per feature.
    """

    def __init__(self, width: int, *, group_size: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        self.group_size = width if group_size is None else group_size
        if self.group_size <= 0 or width % self.group_size:
            raise ValueError("group_size must be a positive divisor of the feature width.")
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, inputs: Tensor) -> Tensor:
        groups = inputs.unflatten(-1, (self.weight.numel() // self.group_size, self.group_size))
        normalized = _unit_rms(groups, self.eps).flatten(-2)
        return (normalized * (1 + self.weight.float())).to(inputs.dtype)


class GatedRMSNorm(nn.Module):
    """
    Normalize each DeltaNet value head before applying its elementwise output gate.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.linear_value_head_dim))
        self.eps = config.rms_norm_eps
        self.gate = activation(config.output_gate_type)

    def forward(self, inputs: Tensor, gate: Tensor) -> Tensor:
        scaled = self.weight * _unit_rms(inputs, self.eps).to(inputs.dtype)
        return (scaled * self.gate(gate.float())).to(inputs.dtype)


class RotaryEmbedding(nn.Module):
    """
    Build cosine and sine tables for text [batch, length] or multimodal [3, batch, length] positions.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.theta = config.rope_theta
        self.rotary_dim = config.rotary_dim
        # Each frequency pair uses one axis, cycling through time, height, and width.
        sections = config.mrope_section
        axes = [axis for pair in range(max(sections)) for axis, count in enumerate(sections) if pair < count]
        self.axes = nn.Buffer(torch.tensor(axes, dtype=torch.long), persistent=False)

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        if positions.ndim == 2:
            coordinates = positions.unsqueeze(-1)
        elif positions.ndim == 3 and positions.shape[0] == 3:
            coordinates = positions.movedim(0, -1).index_select(-1, self.axes)
        else:
            raise ValueError("Expected [batch, length] or [3, batch, length] positions.")

        # Compute in float32 even if the rest of the model was cast to lower precision.
        powers = torch.arange(0, self.rotary_dim, 2, device=positions.device, dtype=torch.float32) / self.rotary_dim
        angles = coordinates.float() * (1.0 / self.theta**powers)
        return angles.cos().repeat(1, 1, 2), angles.sin().repeat(1, 1, 2)


def apply_rotary(heads: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    """
    Rotate the leading features of [batch, length, heads, width] queries or keys.
    """
    width = cosine.shape[-1]
    prefix = heads[..., :width]
    first, second = prefix.chunk(2, dim=-1)
    quarter_turn = torch.cat((-second, first), dim=-1)
    rotated = prefix * cosine.to(heads.dtype).unsqueeze(-2) + quarter_turn * sine.to(heads.dtype).unsqueeze(-2)
    return torch.cat((rotated, heads[..., width:]), dim=-1)


class GatedResidual(nn.Module):
    """
    Mix parallel residual streams into one block input and compute a write gate for each stream.

    The final readout only mixes streams, so it needs no write projection.
    """

    def __init__(self, config: TextConfigType, *, final: bool = False) -> None:
        super().__init__()
        self.count = config.hc_count
        self.width = config.hidden_size
        total_width = self.count * self.width
        self.norm = RMSNorm(total_width, group_size=self.width, eps=config.rms_norm_eps)
        self.mix_down = projection(total_width, config.hc_lowrank, config)
        self.mix_up = projection(config.hc_lowrank, total_width, config)
        self.inject_gate = None if final else projection(total_width, self.count, config)

    def forward(self, streams: Tensor) -> tuple[Tensor, Tensor | None]:
        normalized = self.norm(streams)
        compressed = functional.silu(self.mix_down(normalized) / self.count)
        features = normalized * self.mix_up(compressed).sigmoid()
        mixed = features.unflatten(-1, (self.count, self.width)).mean(dim=-2)
        if self.inject_gate is None:
            return mixed, None
        weights = 2 * (self.inject_gate(normalized) / self.count).sigmoid()
        return mixed, weights


def inject_residual(streams: Tensor, update: Tensor, weights: Tensor) -> Tensor:
    """
    Add the block output back to the original streams with one weight per token and stream.
    """
    weighted = weights.unsqueeze(-1) * update.unsqueeze(-2)
    return streams + weighted.flatten(-2)
