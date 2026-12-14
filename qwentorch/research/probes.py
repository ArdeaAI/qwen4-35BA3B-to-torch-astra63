"""
Measure paired recall and intervene on the old write at the final read only.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional

from qwentorch.model.decoder import TextDecoder
from qwentorch.research.revisions import RECORDS, PairsType
from qwentorch.research.transport import first_layer, project_first_layer, read_transfer


def patched_logits(model: TextDecoder, tokens: Tensor, heads: Tensor, delta: Tensor) -> Tensor:
    """
    Add [batch, selected heads, value width] before first-layer RMS normalization.
    Let the rest of the decoder respond normally, including the sparse indexer.
    """

    def patch(module: nn.Module, inputs: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        read, gate = inputs
        changed = read.clone()
        changed[:, -1, heads] += delta
        return changed, gate

    handle = first_layer(model).norm.register_forward_pre_hook(patch)
    try:
        return model(tokens).logits[:, -1]
    finally:
        handle.remove()


@torch.no_grad()
def measure(model: TextDecoder, pairs: PairsType, heads: Tensor) -> dict[str, Tensor]:
    """
    Return one observation per pair. No teacher forcing or restriction of the vocabulary.
    """
    tokens, answers = pairs.tokens, pairs.answers
    logits = model(tokens).logits[:, -1]
    correct = (logits.argmax(-1) == answers).view(-1, 2)
    nll = functional.cross_entropy(logits, answers, reduction="none").view(-1, 2).mean(1)

    terms = project_first_layer(model, tokens)
    paths = read_transfer(terms)
    coefficients = paths.coefficients(terms.key.size(-1)).index_select(2, heads)
    rows = torch.arange(pairs.old.numel())
    live = coefficients[::2][rows, pairs.old]
    stale = coefficients[1::2][rows, pairs.old]
    fresh = coefficients[1::2][rows, pairs.new]

    # Both branches have the very same old value vector. In revised histories
    # restore only its old coefficient. A cyclic feature shift preserves every
    # head's perturbation norm while breaking alignment with the value code.
    old_value = terms.value[1::2][rows, pairs.old].index_select(1, heads)
    restore = (live - stale).unsqueeze(-1) * old_value
    revised = tokens[1::2]

    def margin(scores: Tensor) -> Tensor:
        return scores[rows, answers[1::2]] - scores[rows, answers[::2]]

    original = margin(logits[1::2])
    restored = patched_logits(model, revised, heads, restore)
    sham = patched_logits(model, revised, heads, restore.roll(1, dims=-1))
    metrics = {
        "joint": correct.all(1).float(),
        "keep": correct[:, 0].float(),
        "revise": correct[:, 1].float(),
        "nll": nll,
        "live": live.abs().mean(1),
        "stale": stale.abs().mean(1),
        "fresh": fresh.abs().mean(1),
        "restore_joint": (correct[:, 0] & (restored.argmax(-1) == answers[1::2])).float(),
        "sham_joint": (correct[:, 0] & (sham.argmax(-1) == answers[1::2])).float(),
        "restore_drop": original - margin(restored),
        "sham_drop": original - margin(sham),
    }
    if tokens.size(1) > 3 * RECORDS + 2:
        decoy = model(pairs.late_decoy()).logits[:, -1]
        if not torch.isfinite(decoy).all():
            raise FloatingPointError("Non-finite logits after inserting the decoy.")
        metrics["decoy_joint"] = (decoy.argmax(-1) == answers).view(-1, 2).all(1).float()
    return metrics
