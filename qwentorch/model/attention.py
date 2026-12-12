"""
Select relevant blocks of past tokens and apply causal Qwen Sparse Attention.
"""

from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import RMSNorm, apply_rotary, projection


class SparseAttentionIndexer(nn.Module):
    """
    Rank complete blocks with a shared key head and return token positions for each query.

    All attention heads use the same selection. A position of -1 marks an unused slot.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.heads = config.indexer_n_heads
        self.width = config.indexer_head_dim
        self.block_size = config.indexer_compress_ratio
        self.block_budget = config.indexer_budget // self.block_size
        self.rotary_dim = config.rotary_dim
        self.query_key = projection(config.hidden_size, (self.heads + 1) * self.width, config)
        self.query_norm = RMSNorm(self.width, eps=config.rms_norm_eps)
        self.key_norm = RMSNorm(self.width, eps=config.rms_norm_eps)

    def _score_blocks(self, inputs: Tensor, cosine: Tensor, sine: Tensor, blocks: Tensor) -> Tensor:
        heads = self.query_key(inputs).unflatten(-1, (self.heads + 1, self.width))
        queries = apply_rotary(self.query_norm(heads[:, :, :-1]), cosine, sine)
        keys = heads[:, :, -1]

        # Pool unrotated keys, then give the whole block its first token's position.
        batch = torch.arange(inputs.size(0), device=inputs.device)
        pooled = keys[batch[:, None, None], blocks].float().mean(dim=2)
        starts = blocks[:, :, 0]
        block_cosine = cosine[batch[:, None], starts]
        block_sine = sine[batch[:, None], starts]
        normalized = self.key_norm(pooled.to(keys.dtype)).unsqueeze(2)
        block_keys = apply_rotary(normalized, block_cosine, block_sine).squeeze(2)

        scores = torch.einsum("bthd,bsd->bths", queries.float(), block_keys.float())
        return scores.relu().sum(dim=2) / sqrt(self.width)

    def _select_tokens(self, scores: Tensor, counts: Tensor, order: Tensor) -> Tensor:
        complete = counts.unsqueeze(-1) // self.block_size
        candidates = torch.arange(scores.size(-1), device=scores.device)
        scores = scores.masked_fill(candidates >= complete, -torch.inf)
        # Stable ties keep the same prefix selection when more tokens arrive.
        best = scores.argsort(dim=-1, descending=True, stable=True)[..., : self.block_budget]
        best = best.masked_fill(best >= complete, -1)
        offsets = torch.arange(self.block_size, device=scores.device)
        selected = (best.unsqueeze(-1) * self.block_size + offsets).flatten(-2)

        # The unfinished block is visible up to the query, outside the complete-block budget.
        tail = complete * self.block_size + offsets[:-1]
        ranks = torch.cat((selected, tail), dim=-1)
        valid = (ranks >= 0) & (ranks < counts.unsqueeze(-1))
        batch = torch.arange(order.size(0), device=order.device)
        positions = order[batch[:, None, None], ranks.masked_fill(~valid, 0)]
        return positions.masked_fill(~valid, -1)

    def forward(self, inputs: Tensor, position_embeddings: tuple[Tensor, Tensor], *, attention_mask: Tensor | None = None) -> Tensor:
        if inputs.ndim != 3 or inputs.size(1) == 0 or inputs.size(2) != self.query_key.in_features:
            raise ValueError(f"Expected a nonempty sequence of shape [batch, length, {self.query_key.in_features}].")
        batch, length, _ = inputs.shape
        cosine, sine = position_embeddings
        if cosine.shape != sine.shape or cosine.shape not in ((1, length, self.rotary_dim), (batch, length, self.rotary_dim)):
            raise ValueError("Rotary tables must match the sequence length and rotary width, with one row per batch item or one shared row.")

        order = torch.arange(length, device=inputs.device).expand(batch, -1)
        if attention_mask is None:
            counts = order + 1
        else:
            if attention_mask.shape != (batch, length):
                raise ValueError("Expected an attention mask of shape [batch, length].")
            valid = attention_mask.bool()
            counts = valid.long().cumsum(dim=1).masked_fill(~valid, 0)
            # Move padding behind the real tokens while preserving their original order.
            order = (order + (~valid) * length).argsort(dim=1)

        block_count = length // self.block_size
        blocks = order[:, : block_count * self.block_size].unflatten(1, (block_count, self.block_size))
        scores = self._score_blocks(inputs, cosine.expand(batch, -1, -1), sine.expand(batch, -1, -1), blocks)
        return self._select_tokens(scores, counts, order)


class QwenSparseAttention(nn.Module):
    """
    Apply grouped-query attention to the tokens chosen by the indexer, then gate each output feature.
    """

    def __init__(self, config: TextConfigType) -> None:
        super().__init__()
        self.indexer = SparseAttentionIndexer(config)
        self.width = config.head_dim
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.dropout = config.attention_dropout
        query_width = self.heads * self.width
        kv_width = self.kv_heads * self.width
        self.query_gate = projection(config.hidden_size, 2 * query_width, config, bias=config.attention_bias)
        self.key = projection(config.hidden_size, kv_width, config, bias=config.attention_bias)
        self.value = projection(config.hidden_size, kv_width, config, bias=config.attention_bias)
        self.output = projection(query_width, config.hidden_size, config, bias=config.attention_bias)
        self.query_norm = RMSNorm(self.width, eps=config.rms_norm_eps)
        self.key_norm = RMSNorm(self.width, eps=config.rms_norm_eps)

    def forward(self, inputs: Tensor, position_embeddings: tuple[Tensor, Tensor], *, attention_mask: Tensor | None = None) -> Tensor:
        selected = self.indexer(inputs, position_embeddings, attention_mask=attention_mask)
        query, gate = self.query_gate(inputs).unflatten(-1, (self.heads, 2 * self.width)).chunk(2, dim=-1)
        key = self.key(inputs).unflatten(-1, (self.kv_heads, self.width))
        value = self.value(inputs).unflatten(-1, (self.kv_heads, self.width))
        query = apply_rotary(self.query_norm(query), *position_embeddings)
        key = apply_rotary(self.key_norm(key), *position_embeddings)

        # Each KV head serves a group of queries. Gather its selected tokens only once.
        batch = torch.arange(inputs.size(0), device=inputs.device)[:, None, None]
        slots = selected.clamp_min(0)
        keys = key[batch, slots].transpose(2, 3)
        values = value[batch, slots].transpose(2, 3)
        groups = query.unflatten(2, (self.kv_heads, self.heads // self.kv_heads))
        logits = (groups @ keys.transpose(-1, -2)) / sqrt(self.width)

        # Use a finite floor and zero unused weights so fully padded queries stay finite.
        unused = (selected < 0)[:, :, None, None, :]
        logits = logits.masked_fill(unused, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=-1, dtype=torch.float32).masked_fill(unused, 0).to(query.dtype)
        weights = functional.dropout(weights, p=self.dropout, training=self.training)
        attended = (weights @ values).flatten(2, 3)
        output = self.output((attended * gate.sigmoid()).flatten(2))
        if attention_mask is not None:
            output = output.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
        return output
