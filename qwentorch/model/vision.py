"""
Encode image and video patches into visual embeddings for the language model.
"""

from math import isqrt

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.config import VisionConfigType
from qwentorch.model.layers import activation, apply_rotary


def vision_rotary(config: VisionConfigType, height: int, width: int, *, device: torch.device) -> tuple[Tensor, Tensor]:
    """
    Allocate half of each attention head's rotary pairs to rows and the other half to columns.
    """
    axis_width = config.hidden_size // config.num_heads // 2
    powers = torch.arange(0, axis_width, 2, device=device, dtype=torch.float32) / axis_width
    frequencies = 1.0 / (10_000**powers)
    rows, columns = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    coordinates = torch.stack((rows, columns), dim=-1).reshape(-1, 2, 1)
    angles = (coordinates * frequencies).flatten(1).repeat(1, 2).unsqueeze(0)
    return angles.cos(), angles.sin()


class VisionBlock(nn.Module):
    """
    Let each patch attend to every other patch in its temporal group, then update it with a feed-forward network.
    """

    def __init__(self, config: VisionConfigType) -> None:
        super().__init__()
        width = config.hidden_size
        self.heads = config.num_heads
        self.attention_norm = nn.LayerNorm(width, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(width, config.intermediate_size),
            activation(config.hidden_act),
            nn.Linear(config.intermediate_size, width),
        )

    def forward(self, patches: Tensor, position_embeddings: tuple[Tensor, Tensor]) -> Tensor:
        projected = self.qkv(self.attention_norm(patches))
        query, key, value = projected.unflatten(-1, (3, self.heads, -1)).unbind(dim=2)
        query = apply_rotary(query.float(), *position_embeddings).to(value.dtype)
        key = apply_rotary(key.float(), *position_embeddings).to(value.dtype)
        attended = functional.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        patches = patches + self.output(attended.transpose(1, 2).flatten(2))
        return patches + self.mlp(self.mlp_norm(patches))


class PatchMerger(nn.Module):
    """
    Normalize individual patches and project each square of neighbors to one text-width vector.
    """

    def __init__(self, config: VisionConfigType) -> None:
        super().__init__()
        self.size = config.spatial_merge_size
        width = config.hidden_size * self.size**2
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mix = nn.Linear(width, width)
        self.output = nn.Linear(width, config.out_hidden_size)

    def forward(self, grid: Tensor) -> Tensor:
        time, height, width, channels = grid.shape
        size = self.size
        squares = self.norm(grid).reshape(time, height // size, size, width // size, size, channels)
        # Keep the two patch indices inside each square adjacent before flattening.
        neighbors = squares.transpose(2, 3).flatten(3)
        return self.output(functional.gelu(self.mix(neighbors)))


class VisionEncoder(nn.Module):
    """
    Encode one floating-point image [channels, height, width] or video [frames, channels, height, width].
    """

    def __init__(self, config: VisionConfigType) -> None:
        super().__init__()
        self.config = config
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.patch_embed = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=kernel, stride=kernel)
        self.position = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.blocks = nn.ModuleList(VisionBlock(config) for _ in range(config.depth))
        self.merger = PatchMerger(config)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv3d, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_range)
            if isinstance(module, (nn.Linear, nn.Conv3d)) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def position_grid(self, height: int, width: int) -> Tensor:
        """
        Resample the learned square grid to the patch grid, keeping the corners fixed.
        """
        side = isqrt(self.config.num_position_embeddings)
        grid = self.position.weight.T.reshape(1, -1, side, side)
        resized = functional.interpolate(grid.float(), size=(height, width), mode="bilinear", align_corners=True)
        return resized[0].movedim(0, -1).to(grid.dtype)

    def forward(self, pixels: Tensor) -> Tensor:
        """
        Return [temporal groups, merged rows, merged columns, text width] in reading order.
        """
        if pixels.ndim == 3:
            pixels = pixels.unsqueeze(0)
        if pixels.ndim != 4 or not pixels.is_floating_point() or pixels.numel() == 0 or pixels.size(1) != self.config.in_channels:
            raise ValueError(f"Expected nonempty floating-point image or video pixels with {self.config.in_channels} channels.")
        unit = self.config.patch_size * self.config.spatial_merge_size
        if pixels.size(2) % unit or pixels.size(3) % unit:
            raise ValueError(f"The height and width in pixels must be multiples of {unit}.")

        # A still image fills a whole temporal patch. An incomplete video patch repeats its last frame.
        padding = -pixels.size(0) % self.config.temporal_patch_size
        if padding:
            pixels = torch.cat((pixels, pixels[-1:].expand(padding, -1, -1, -1)))
        volume = pixels.transpose(0, 1).unsqueeze(0).to(self.patch_embed.weight.dtype)
        grid = self.patch_embed(volume)[0].movedim(0, -1)
        height, width = grid.shape[1:3]
        patches = (grid + self.position_grid(height, width).to(grid.dtype)).flatten(1, 2)
        positions = vision_rotary(self.config, height, width, device=grid.device)
        # Treat temporal groups as the batch so attention never crosses from one group into another.
        for block in self.blocks:
            patches = block(patches, positions)
        return self.merger(patches.unflatten(1, (height, width)))
