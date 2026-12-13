from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG
from qwentorch.model.vision import VisionEncoder, vision_rotary


def test_vision_rotates_rows_and_columns_separately() -> None:
    config = TINY_CONFIG.vision_config
    cosine, sine = vision_rotary(config, 2, 3, device=torch.device("cpu"))
    # Patch (1, 2) is the last patch in a two-row, three-column grid.
    angles = torch.tensor([1.0, 0.01, 2.0, 0.02]).repeat(2)
    assert_close(cosine[0, 5], angles.cos())
    assert_close(sine[0, 5], angles.sin())
    assert_close(sine[0, 0], torch.zeros(8))


@torch.no_grad()
def test_merger_groups_neighbors_in_row_major_order() -> None:
    model = VisionEncoder(TINY_CONFIG.vision_config)
    grid = torch.arange(32.0).expand(1, 4, 4, -1).clone()
    grid[..., 0] = torch.arange(16.0).view(4, 4)
    normalized = model.merger.norm(grid).flatten(1, 2)
    order = torch.tensor([[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]])
    groups = normalized[:, order].reshape(1, 2, 2, 128)
    expected = model.merger.output(torch.nn.functional.gelu(model.merger.mix(groups)))
    assert_close(model.merger(grid), expected)


@torch.no_grad()
def test_learned_grid_interpolates_to_rectangular_patch_coordinates() -> None:
    config = replace(TINY_CONFIG.vision_config, num_position_embeddings=4)
    model = VisionEncoder(config)
    model.position.weight[:, 0] = torch.tensor([0.0, 3.0, 6.0, 9.0])
    positions = model.position_grid(2, 4)
    assert_close(positions[..., 0], torch.tensor([[0.0, 1.0, 2.0, 3.0], [6.0, 7.0, 8.0, 9.0]]))


@torch.no_grad()
def test_video_attention_stays_within_frame_pairs_and_repeats_the_last_frame() -> None:
    model = VisionEncoder(TINY_CONFIG.vision_config)
    video = torch.randn(3, 3, 16, 24)
    features = model(video)
    assert features.shape == (2, 2, 3, 64)
    assert_close(features[:1], model(video[:2]))
    assert_close(features[1:], model(video[2]))
    assert_close(features, model(torch.cat((video, video[-1:]))))


def test_invalid_pixels_are_rejected_before_convolution() -> None:
    model = VisionEncoder(TINY_CONFIG.vision_config)
    for shape in ((3, 8), (0, 3, 8, 8), (1, 8, 8), (3, 8, 12), (3, 0, 8)):
        with pytest.raises(ValueError, match="pixels"):
            model(torch.empty(shape))
    with pytest.raises(ValueError, match="pixels"):
        model(torch.zeros(3, 8, 8, dtype=torch.uint8))


def test_full_vision_shapes_without_allocating_weights() -> None:
    with torch.device("meta"):
        model = VisionEncoder(FULL_CONFIG.vision_config)
        assert model.patch_embed.weight.shape == (1152, 3, 2, 16, 16)
        assert len(model.blocks) == 27
        assert model.merger.mix.weight.shape == (4608, 4608)
        assert model.merger.output.weight.shape == (2048, 4608)
        assert model(torch.empty(4, 3, 64, 96)).shape == (2, 2, 3, 2048)
