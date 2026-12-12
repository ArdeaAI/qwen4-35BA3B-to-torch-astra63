"""
Map token IDs and consecutive groups of tokens to token and n-gram embeddings.
"""

from itertools import accumulate, count, islice
from math import isqrt, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import RMSNorm, projection


def token_embedding(config: TextConfigType) -> nn.Embedding:
    """
    Create the lookup table that supplies the decoder's initial token vectors.
    """
    table = nn.Embedding(config.vocab_size, config.hidden_size)
    nn.init.normal_(table.weight, std=config.initializer_range)
    return table


def _is_prime(number: int) -> bool:
    return number >= 2 and all(number % divisor for divisor in range(2, isqrt(number) + 1))


def _hash_multipliers(config: TextConfigType, layer_index: int) -> tuple[int, ...]:
    """
    Derive an odd multiplier per token position using Qwen's SplitMix64 sequence.
    """
    # The reference seed is 1234. Layers are numbered within the list of embedding layers.
    seed = 1234 + 10_007 * layer_index
    mask = (1 << 64) - 1
    # Keep the product of each token ID and its multiplier within signed int64.
    bound = ((1 << 63) - 1) // config.vocab_size // 2
    multipliers = []
    for position in range(config.ngram_size):
        value = (seed + (position + 2) * 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        multipliers.append(2 * (value % bound) + 1)
    return tuple(multipliers)


class NGramEmbedding(nn.Module):
    """
    Hash recent tokens into independent prime-sized tables packed into a single embedding.
    """

    def __init__(self, config: TextConfigType, *, layer_id: int) -> None:
        super().__init__()
        if layer_id not in config.ple_layer_ids:
            raise ValueError(f"Expected a one-based layer_id in {config.ple_layer_ids}, got {layer_id}.")
        layer_index = config.ple_layer_ids.index(layer_id)
        self.eos_token_id = config.eos_token_id
        self.multipliers = _hash_multipliers(config, layer_index)

        heads = (config.ngram_size - 1) * config.heads_per_ngram
        start = layer_index * heads
        primes = filter(_is_prime, count(config.ngram_vocab_size_base))
        sizes = list(islice(primes, start, start + heads))
        offsets = list(accumulate(sizes, initial=0))
        shape = (config.ngram_size - 1, config.heads_per_ngram)
        self.sizes = nn.Buffer(torch.tensor(sizes).view(shape), persistent=False)
        self.offsets = nn.Buffer(torch.tensor(offsets[:-1]).view(shape), persistent=False)

        divisor = config.make_ngram_vocab_size_divisible_by
        rows = ((offsets[-1] + divisor - 1) // divisor) * divisor
        self.table = nn.Embedding(rows, config.ple_embed_dim // heads)
        nn.init.normal_(self.table.weight, std=config.initializer_range)

    def hash_ids(self, input_ids: Tensor) -> Tensor:
        """
        Return table rows for each [batch, length, head] without looking across document boundaries.
        """
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer token IDs of shape [batch, length].")
        tokens = input_ids.long()
        mixed = tokens * self.multipliers[0]
        past_boundary = torch.zeros_like(tokens, dtype=torch.bool)
        hashes = []
        for distance, multiplier in enumerate(self.multipliers[1:], start=1):
            previous = functional.pad(tokens, (distance, 0), value=self.eos_token_id)[:, : tokens.size(1)]
            past_boundary = past_boundary | (previous == self.eos_token_id)
            previous = previous.masked_fill(past_boundary, self.eos_token_id)
            # The first step forms a bigram. Each further step adds one older token.
            mixed = mixed ^ (previous * multiplier)
            hashes.append(mixed)

        by_order = torch.stack(hashes, dim=-1).unsqueeze(-1)
        return (by_order % self.sizes + self.offsets).flatten(-2)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.table(self.hash_ids(input_ids)).flatten(-2)


class PerLayerEmbedding(nn.Module):
    """
    Compute an additive n-gram update for each residual stream at a one-based decoder layer.
    """

    def __init__(self, config: TextConfigType, *, layer_id: int) -> None:
        super().__init__()
        self.embedding = NGramEmbedding(config, layer_id=layer_id)
        self.width = config.hidden_size
        self.count = config.hc_count
        total_width = self.count * self.width
        self.key = projection(config.ple_embed_dim, total_width, config)
        self.value = projection(config.ple_embed_dim, self.width, config)
        self.key_norm = RMSNorm(total_width, group_size=self.width, eps=config.rms_norm_eps)
        self.query_norm = RMSNorm(total_width, group_size=self.width, eps=config.rms_norm_eps)
        self.conv_norm = RMSNorm(total_width, group_size=self.width, eps=config.rms_norm_eps)

        # Left padding preserves length without letting later tokens affect earlier updates.
        self.left_padding = (config.ple_conv_kernel_size - 1) * config.ngram_size
        self.convolution = nn.Conv1d(
            total_width,
            total_width,
            config.ple_conv_kernel_size,
            groups=total_width,
            dilation=config.ngram_size,
            bias=False,
        )
        nn.init.normal_(self.convolution.weight, std=config.initializer_range)

    def forward(self, streams: Tensor, input_ids: Tensor, *, attention_mask: Tensor | None = None) -> Tensor:
        if streams.shape != (*input_ids.shape, self.count * self.width):
            raise ValueError("Expected one set of residual streams per token.")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("The attention mask must match the token IDs.")
            attention_mask = attention_mask.bool()
            input_ids = input_ids.masked_fill(~attention_mask, self.embedding.eos_token_id)

        embeddings = self.embedding(input_ids)
        # Each stream compares its own query and key but reads the same value.
        keys = self.key_norm(self.key(embeddings)).unflatten(-1, (self.count, self.width))
        queries = self.query_norm(streams).unflatten(-1, (self.count, self.width))
        score = (queries * keys).sum(dim=-1, keepdim=True) / sqrt(self.width)
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        update = (gate * self.value(embeddings).unsqueeze(-2)).flatten(-2)
        if attention_mask is not None:
            update = update * attention_mask.unsqueeze(-1).to(update.dtype)

        channels = self.conv_norm(update).transpose(1, 2)
        context = self.convolution(functional.pad(channels, (self.left_padding, 0)))
        return update + functional.silu(context).transpose(1, 2)
