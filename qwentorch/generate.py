"""
Continue a prompt by sampling tokens from the language model's predictions.
"""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from qwentorch.data import ByteTokenizer
from qwentorch.model.decoder import TextDecoder


@dataclass(frozen=True, kw_only=True)
class GenerationConfigType:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_k: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        if not isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative.")
        choices = ByteTokenizer.config.eos_token_id + 1
        if self.top_k is not None and (type(self.top_k) is not int or not 1 <= self.top_k <= choices):
            raise ValueError(f"top_k must be between 1 and {choices}.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a nonnegative signed 64-bit integer.")


def _next_token(logits: Tensor, config: GenerationConfigType, generator: torch.Generator) -> int:
    """
    Choose among the 256 bytes and the end token. Vision placeholders are never text predictions.
    """
    scores = logits[: ByteTokenizer.config.eos_token_id + 1].cpu()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("The decoder produced non-finite text scores.")
    if config.temperature == 0:
        return int(scores.argmax().item())

    candidates = None
    if config.top_k is not None:
        scores, candidates = scores.topk(config.top_k)
    # Subtract the maximum before scaling so even a small temperature keeps the largest logit finite.
    probabilities = ((scores.double() - scores.max()) / config.temperature).softmax(dim=0)
    index = int(torch.multinomial(probabilities, 1, generator=generator).item())
    return index if candidates is None else int(candidates[index].item())


@torch.inference_mode()
def generate(model: TextDecoder, prompt: str, config: GenerationConfigType = GenerationConfigType()) -> str:
    """
    Return only the continuation, recomputing the most recent context after each new byte.
    """
    tokenizer = ByteTokenizer()
    if model.config.eos_token_id != tokenizer.config.eos_token_id or model.config.vocab_size != tokenizer.config.vocab_size:
        raise ValueError("Text generation requires a tiny byte-tokenizer decoder.")
    tokens = [model.config.bos_token_id, *tokenizer.encode(prompt)]
    start = len(tokens)
    context = model.config.max_position_embeddings
    device = model.embed_tokens.weight.device
    generator = torch.Generator().manual_seed(config.seed)

    was_training = model.training
    model.eval()
    try:
        for _ in range(config.max_new_tokens):
            input_ids = torch.tensor([tokens[-context:]], dtype=torch.long, device=device)
            logits = model(input_ids).logits[0, -1]
            token = _next_token(logits, config, generator)
            if token == model.config.eos_token_id:
                break
            tokens.append(token)
    finally:
        model.train(was_training)

    # A sampled sequence can end halfway through a UTF-8 character or contain invalid bytes.
    return tokenizer.decode(tokens[start:], errors="backslashreplace")
