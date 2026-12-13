"""
Assemble the decoder layers and project their final hidden states to next-token logits.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from qwentorch.model.attention import QwenSparseAttention
from qwentorch.model.config import LayerType, TextConfigType
from qwentorch.model.delta_net import GatedDeltaNet
from qwentorch.model.embeddings import PerLayerEmbedding, token_embedding
from qwentorch.model.experts import MixtureOfExperts
from qwentorch.model.layers import GatedResidual, RotaryEmbedding, inject_residual, projection
from qwentorch.model.mtp import MultiTokenPrediction


@dataclass(frozen=True)
class TextOutputType:
    """
    Next-token logits and one shorter sequence of logits per auxiliary prediction step.
    """

    logits: Tensor
    mtp_logits: tuple[Tensor, ...] = ()


class DecoderLayer(nn.Module):
    """
    Read from and write to the residual streams twice, first for attention and then for experts.
    """

    def __init__(self, config: TextConfigType, layer_type: LayerType, *, layer_id: int | None = None) -> None:
        super().__init__()
        self.ple = PerLayerEmbedding(config, layer_id=layer_id) if layer_id is not None and layer_id in config.ple_layer_ids else None
        self.attention_residual = GatedResidual(config)
        self.attention = GatedDeltaNet(config) if layer_type == "linear_attention" else QwenSparseAttention(config)
        self.expert_residual = GatedResidual(config)
        self.experts = MixtureOfExperts(config)

    def forward(
        self,
        streams: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        if self.ple is not None:
            if input_ids is None:
                raise ValueError("Per-layer embeddings require token IDs.")
            streams = streams + self.ple(streams, input_ids, attention_mask=attention_mask)

        inputs, weights = self.attention_residual(streams)
        if isinstance(self.attention, GatedDeltaNet):
            update = self.attention(inputs, attention_mask=attention_mask)
        else:
            update = self.attention(inputs, position_embeddings, attention_mask=attention_mask)
        streams = inject_residual(streams, update, weights)

        inputs, weights = self.expert_residual(streams)
        return inject_residual(streams, self.experts(inputs), weights)


class TextDecoder(nn.Module):
    """
    Predict the next token from each prefix, optionally extending it with known tokens for MTP.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = token_embedding(config)
        self.rotary = RotaryEmbedding(config)
        self.layers = nn.ModuleList(DecoderLayer(config, kind, layer_id=number) for number, kind in enumerate(config.layer_types, 1))
        self.readout = GatedResidual(config, final=True)
        self.lm_head = projection(config.hidden_size, config.vocab_size, config)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        mtp_layers = nn.ModuleList(DecoderLayer(config, kind) for kind in config.mtp_layer_types)
        self.mtp = MultiTokenPrediction(config, mtp_layers) if mtp_layers else None
        self.mtp_embedding = token_embedding(config) if mtp_layers and config.mtp_use_dedicated_embeddings else None

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        mtp_steps: int = 0,
        inputs_embeds: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> TextOutputType:
        """
        Score integer token IDs of shape [batch, length]. A zero in the attention mask marks padding.
        With visual embeddings, the original token IDs still supply the n-grams for per-layer embeddings.

        At position t the main logits predict token t+1. Auxiliary step k consumes token t+k
        and predicts t+k+1, so its output has length minus k positions.
        """
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer token IDs of shape [batch, length].")
        batch, length = input_ids.shape
        if batch == 0 or not 1 <= length <= self.config.max_position_embeddings:
            raise ValueError(f"Expected a nonempty batch with 1 to {self.config.max_position_embeddings} tokens per sequence.")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("The attention mask must match the token IDs.")
            attention_mask = attention_mask.bool()
        if not isinstance(mtp_steps, int) or not 0 <= mtp_steps < length:
            raise ValueError("mtp_steps must be a nonnegative integer smaller than the sequence length.")
        if mtp_steps and self.mtp is None:
            raise ValueError("mtp_steps requires at least one MTP layer.")

        embeddings = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if embeddings.shape != (batch, length, self.config.hidden_size):
            raise ValueError("Expected one text-width embedding per token.")
        if position_ids is None:
            position_ids = torch.arange(length, device=input_ids.device).unsqueeze(0)
        elif position_ids.shape not in ((batch, length), (3, batch, length)):
            raise ValueError("Expected text or three-axis positions matching the token IDs.")
        position_embeddings = self.rotary(position_ids)
        streams = embeddings.repeat(1, 1, self.config.hc_count)
        for layer in self.layers:
            streams = layer(streams, position_embeddings, input_ids=input_ids, attention_mask=attention_mask)
        hidden, _ = self.readout(streams)
        logits = self.lm_head(hidden)

        if not mtp_steps or self.mtp is None:
            return TextOutputType(logits)
        if self.mtp_embedding is not None:
            embeddings = self.mtp_embedding(input_ids)
        cosine, sine = position_embeddings
        auxiliary = []
        for step in range(1, mtp_steps + 1):
            # A valid pair needs both a prefix state and the token that extends it.
            if attention_mask is not None:
                attention_mask = attention_mask[:, :-1] & attention_mask[:, 1:]
            next_positions = (cosine[:, step:], sine[:, step:])
            streams, hidden = self.mtp(streams[:, :-1], embeddings[:, step:], next_positions, attention_mask=attention_mask)
            auxiliary.append(self.lm_head(hidden))
        return TextOutputType(logits, tuple(auxiliary))
