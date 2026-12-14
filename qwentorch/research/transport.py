"""
Train the change in a DeltaNet read caused by revising an earlier assignment.
"""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

from qwentorch.model.decoder import DecoderLayer, TextDecoder
from qwentorch.model.delta_net import DeltaInputsType, GatedDeltaNet, unit_length


@dataclass(frozen=True)
class TransferType:
    """
    One scalar per batch item, source position and value head for the final query.
    """

    address: Tensor
    directional: Tensor
    log_survival: Tensor

    def coefficients(self, key_width: int) -> Tensor:
        return self.directional * self.log_survival.exp() / sqrt(key_width)


def read_transfer(terms: DeltaInputsType) -> TransferType:
    """
    Factor the final pre-norm read into a signed coefficient for each input value.

    Pull the query backwards through each symmetric rank-one erase. Record the
    current write BEFORE applying its erase, which acts only on older writes.
    The scalar gates commute with all erases. Keep their product in log space.
    """
    group = terms.value.size(2) // terms.key.size(2)
    query = unit_length(terms.query[:, -1]).repeat_interleave(group, dim=1)
    keys = unit_length(terms.key).repeat_interleave(group, dim=2)
    rates = terms.write_rate.float()
    address = rates * (keys * query[:, None]).sum(-1)

    reverse = []
    for key, rate in zip(reversed(keys.unbind(1)), reversed(rates.unbind(1)), strict=True):
        weight = rate * (query * key).sum(-1)
        reverse.append(weight)
        query = query - weight.unsqueeze(-1) * key

    log_keep = terms.log_retention.float()
    later = torch.cat((log_keep[:, 1:], torch.zeros_like(log_keep[:, :1])), dim=1)
    return TransferType(address, torch.stack(reverse[::-1], dim=1), later.flip(1).cumsum(1).flip(1))


def first_layer(model: TextDecoder) -> GatedDeltaNet:
    layer = model.layers[0]
    if layer.ple is not None or not isinstance(layer.attention, GatedDeltaNet):
        raise ValueError("The paired decay control needs a token-local first layer before DeltaNet.")
    return layer.attention


def project_first_layer(model: TextDecoder, tokens: Tensor) -> DeltaInputsType:
    """
    Recompute only the first projection so the decoder API and checkpoint stay unchanged.
    """
    attention = first_layer(model)
    streams = model.embed_tokens(tokens).repeat(1, 1, model.config.hc_count)
    layer = model.layers[0]
    assert isinstance(layer, DecoderLayer)
    inputs, _ = layer.attention_residual(streams)
    return attention.project(inputs)


def slow_heads(layer: GatedDeltaNet) -> Tensor:
    """
    Pick once at initialization. Its sibling shares the key and query but has separate gates.
    """
    groups = layer.key_shape[0]
    decay = layer.log_decay_rate.detach().view(groups, -1)
    return decay.argmin(dim=1) + torch.arange(groups, device=decay.device) * decay.size(1)


# All arms backpropagate the same graph. Zero weights buy a compute-matched CE reference.
# Columns are scalar decay, local addressing, independent transfer and paired transfer.
WEIGHTS = {
    "baseline": (0.0, 0.0, 0.0, 0.0),
    "address": (1.0, 1.0, 0.0, 0.0),
    "absolute": (1.0, 0.0, 1.0, 0.0),
    "edit": (1.0, 0.0, 0.5, 0.5),
}


def transfer_losses(paths: TransferType, heads: Tensor, old: Tensor, new: Tensor) -> Tensor:
    """
    Rows alternate keep and revise. old and new are value positions, one of each per pair.
    """
    if paths.directional.size(0) != 2 * old.numel() or old.ndim != 1 or old.shape != new.shape:
        raise ValueError("Expected two histories per pair and one old and new position per pair.")

    positions = torch.arange(paths.directional.size(1), device=old.device)
    original = (positions == old[:, None]).float()
    revision = (positions == new[:, None]).float()
    target = torch.stack((original, revision), dim=1).unsqueeze(-1)
    matches = torch.stack((original, original + revision), dim=1).unsqueeze(-1)
    address = paths.address.index_select(2, heads).unflatten(0, (-1, 2))
    local = ((address - matches).square().sum(2) / matches.sum(2)).mean()

    # Fit the geometry even when the physical product of retention gates underflows.
    errors = paths.directional.index_select(2, heads).unflatten(0, (-1, 2)) - target
    absolute = errors.square().sum(2).mean()
    difference = (errors[:, 0] - errors[:, 1]).square().sum(1).mean() / 2

    # Same scalar pressure in all supervised arms, over the longest required lifetime.
    keep = paths.log_survival[::2].index_select(2, heads)
    decay = torch.log1p(-10 * keep[torch.arange(old.size(0), device=old.device), old]).mean()
    return torch.stack((decay, local, absolute, difference))
