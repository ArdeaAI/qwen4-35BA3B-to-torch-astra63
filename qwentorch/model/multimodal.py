"""
Combine visual and text embeddings and align their positions for the decoder.
"""

from collections.abc import Iterator, Sequence
from itertools import groupby

import torch
from torch import Tensor, nn

from qwentorch.model.config import Qwen4ConfigType
from qwentorch.model.decoder import TextDecoder, TextOutputType
from qwentorch.model.vision import VisionEncoder

_TEXT = -1


class Qwen4Model(nn.Module):
    """
    Predict tokens from text and optional images or videos, supplied in prompt order across the batch.
    """

    def __init__(self, config: Qwen4ConfigType) -> None:
        super().__init__()
        self.config = config
        self.vision = VisionEncoder(config.vision_config)
        self.decoder = TextDecoder(config.text_config)

    def prepare_inputs(self, input_ids: Tensor, media: Sequence[Tensor], *, attention_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """
        Replace each run of image or video placeholders with one merged grid and assign time, row and column positions.

        A video uses a separate run for each temporal group, with text such as timestamps between runs.
        """
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer token IDs of shape [batch, length].")
        if not input_ids.numel() or input_ids.size(1) > self.config.text_config.max_position_embeddings:
            raise ValueError("Expected a nonempty token batch within the decoder context length.")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("The attention mask must match the token IDs.")

        # Group ordinary text into runs, keeping the two visual token IDs distinct.
        visual = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        kinds = input_ids.masked_fill(~visual, _TEXT)
        embeddings = self.decoder.embed_tokens(input_ids)
        positions = torch.zeros((3, *input_ids.shape), dtype=torch.long, device=input_ids.device)
        items = iter(media)
        indices = torch.arange(input_ids.size(1), device=input_ids.device)
        for batch, row in enumerate(kinds):
            active = indices if attention_mask is None else indices[attention_mask[batch].bool()]
            grids: Iterator[Tensor] = iter(())
            start = 0
            offset = 0
            for kind, run in groupby(row[active].tolist()):
                length = sum(1 for _ in run)
                slots = active[start : start + length]
                start += length
                if kind == _TEXT:
                    positions[:, batch, slots] = offset + torch.arange(length, device=input_ids.device)
                    offset += length
                    continue

                video = kind == self.config.video_token_id
                grid = next(grids, None)
                if grid is None:
                    pixels = next(items, None)
                    if pixels is None:
                        raise ValueError("A visual placeholder group is missing its image or video.")
                    if pixels.ndim != (4 if video else 3):
                        raise ValueError("Expected an image [channels, height, width] or video [frames, channels, height, width] matching the placeholder type.")
                    grids = iter(self.vision(pixels).unbind(0))
                    grid = next(grids)
                elif not video:
                    raise ValueError("Expected another video placeholder group before the next image.")

                height, width, _ = grid.shape
                if length != height * width:
                    raise ValueError(f"Expected {height * width} visual placeholders for a {height} by {width} grid, got {length}.")
                embeddings[batch, slots] = grid.flatten(0, 1).to(embeddings.dtype)
                positions[0, batch, slots] = offset
                positions[1, batch, slots] = offset + torch.arange(height, device=input_ids.device).repeat_interleave(width)
                positions[2, batch, slots] = offset + torch.arange(width, device=input_ids.device).repeat(height)
                # Text continues one step beyond the largest coordinate.
                offset += max(height, width)
            if next(grids, None) is not None:
                raise ValueError("Each video needs one placeholder group per temporal group in the same prompt.")
        if next(items, None) is not None:
            raise ValueError("Found unused images or videos after filling the visual placeholders.")
        return embeddings, positions

    def forward(
        self,
        input_ids: Tensor,
        *,
        media: Sequence[Tensor] = (),
        attention_mask: Tensor | None = None,
        mtp_steps: int = 0,
    ) -> TextOutputType:
        if not media and not ((input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)).any():
            return self.decoder(input_ids, attention_mask=attention_mask, mtp_steps=mtp_steps)
        embeddings, positions = self.prepare_inputs(input_ids, media, attention_mask=attention_mask)
        return self.decoder(input_ids, inputs_embeds=embeddings, position_ids=positions, attention_mask=attention_mask, mtp_steps=mtp_steps)
