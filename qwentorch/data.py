"""
Load training material, tokenize text, and prepare batches of inputs and targets.
"""

import json
from base64 import b64decode
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from itertools import batched
from pathlib import Path
from random import Random

import tiktoken
import torch
from torch import Tensor

from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG


class ByteTokenizer:
    """
    Map ordinary text to IDs 0 through 255, leaving the tiny model's boundary and vision IDs free.
    """

    config = TINY_CONFIG.text_config

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Sequence[int], *, errors: str = "strict") -> str:
        return bytes(tokens).decode("utf-8", errors=errors)


class Qwen4Tokenizer:
    """
    Encode literal text with Qwen4's byte-pair vocabulary. Only the dataset adds document boundaries.
    """

    config = FULL_CONFIG.text_config
    # Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8, tiktoken.model and tokenizer_config.json.
    _sha256 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
    _pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

    def __init__(self, vocab_file: Path) -> None:
        vocabulary = vocab_file.read_bytes()
        if sha256(vocabulary).hexdigest() != self._sha256:
            raise ValueError(f"SHA-256 mismatch for the Qwen4 vocabulary at {vocab_file}.")
        ranks = {}
        for line in vocabulary.splitlines():
            token, rank = line.split()
            ranks[b64decode(token)] = int(rank)
        self.encoding = tiktoken.Encoding(
            "qwen4",
            pat_str=self._pattern,
            mergeable_ranks=ranks,
            special_tokens={},
            explicit_n_vocab=self.config.eos_token_id,
        )

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode_ordinary(text)

    def decode(self, tokens: Sequence[int]) -> str:
        if any(token < 0 or token >= self.encoding.n_vocab for token in tokens):
            raise ValueError("Expected ordinary Qwen4 text tokens.")
        return self.encoding.decode(tokens, errors="strict")


def _example_path(filename: str) -> Path:
    """
    Copy the bundled example into the working directory once, preserving local edits.
    """
    path = Path("datasets") / filename
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        example = files("qwentorch").joinpath(filename).read_bytes()
        with path.open("xb") as stream:
            stream.write(example)
    return path


@dataclass(frozen=True)
class BatchType:
    """
    Aligned [batch, length] tensors. Cross entropy ignores targets with the value -100.
    """

    input_ids: Tensor
    targets: Tensor
    attention_mask: Tensor


def _batches(windows: list[tuple[Tensor, int]], batch_size: int, seed: int | None, *, boundary: int, sequence_length: int | None = None) -> Iterator[BatchType]:
    """
    Each window pairs tokens with the number of initial targets to skip. Only padding is hidden from attention.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if seed is not None:
        windows = windows.copy()
        Random(seed).shuffle(windows)
    for group in batched(windows, batch_size):
        width = sequence_length if sequence_length is not None else max(len(tokens) - 1 for tokens, _ in group)
        inputs = torch.full((len(group), width), boundary, dtype=torch.long)
        targets = torch.full_like(inputs, -100)
        attention_mask = torch.zeros_like(inputs, dtype=torch.bool)
        for row, (tokens, skip) in enumerate(group):
            length = len(tokens) - 1
            inputs[row, :length] = tokens[:-1]
            targets[row, skip:length] = tokens[skip + 1 :]
            attention_mask[row, :length] = True
        yield BatchType(inputs, targets, attention_mask)


class TextDataset:
    """
    Split a UTF-8 file or a directory of .txt files into windows without crossing document boundaries.
    """

    def __init__(self, path: Path | None = None, *, sequence_length: int, tokenizer: ByteTokenizer | Qwen4Tokenizer | None = None) -> None:
        tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        config = tokenizer.config
        if type(sequence_length) is not int or not 1 <= sequence_length <= config.max_position_embeddings:
            raise ValueError(f"sequence_length must be an integer between 1 and {config.max_position_embeddings}.")
        self.sequence_length = sequence_length
        self._boundary = config.eos_token_id
        self._windows: list[tuple[Tensor, int]] = []

        self.source = _example_path("example.txt") if path is None else path
        paths = sorted(file for file in self.source.glob("*.txt") if file.is_file()) if self.source.is_dir() else [self.source]
        if not paths:
            raise ValueError(f"No .txt files found in {self.source}.")
        for document in paths:
            text = document.read_text(encoding="utf-8", newline="")
            if not text:
                raise ValueError(f"Cannot train on an empty document at {document}.")
            tokens = torch.tensor([config.bos_token_id, *tokenizer.encode(text), config.eos_token_id], dtype=torch.long)
            # The final target of one window becomes the first input of the next.
            for start in range(0, len(tokens) - 1, sequence_length):
                self._windows.append((tokens[start : start + sequence_length + 1], 0))

    def batches(self, batch_size: int, *, seed: int | None = None) -> Iterator[BatchType]:
        """
        Yield one epoch in file order, or shuffle the windows reproducibly with a local seed.
        """
        return _batches(self._windows, batch_size, seed, boundary=self._boundary, sequence_length=self.sequence_length)


class InstructionDataset:
    """
    Keep each JSONL instruction and response together so every answer token can attend to the whole prompt.
    """

    def __init__(self, path: Path | None = None, *, sequence_length: int) -> None:
        tokenizer = ByteTokenizer()
        config = tokenizer.config
        if type(sequence_length) is not int or not 1 <= sequence_length <= config.max_position_embeddings:
            raise ValueError(f"sequence_length must be an integer between 1 and {config.max_position_embeddings}.")
        self.source = _example_path("instructions.jsonl") if path is None else path
        self._windows: list[tuple[Tensor, int]] = []
        with self.source.open("rb") as stream:
            for line_number, line in enumerate(stream, 1):
                location = f"{self.source}:{line_number}"
                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise ValueError(f"{location} expected one UTF-8 JSON object per line.") from error
                if not isinstance(record, dict):
                    raise ValueError(f"{location} expected an instruction and response object.")
                for field in ("instruction", "response"):
                    if not isinstance(record.get(field), str) or not record[field].strip():
                        raise ValueError(f"{location} {field} must be a nonempty string.")
                try:
                    instruction = tokenizer.encode(record["instruction"])
                    response = tokenizer.encode(record["response"])
                except UnicodeEncodeError as error:
                    raise ValueError(f"{location} instruction and response must be valid UTF-8 text.") from error
                length = 1 + len(instruction) + len(response)
                if length > sequence_length:
                    raise ValueError(f"{location} needs {length} input tokens, exceeding sequence_length={sequence_length}.")
                tokens = torch.tensor([config.bos_token_id, *instruction, *response, config.eos_token_id], dtype=torch.long)
                self._windows.append((tokens, len(instruction)))
        if not self._windows:
            raise ValueError(f"No instruction and response pairs in {self.source}.")

    def batches(self, batch_size: int, *, seed: int | None = None) -> Iterator[BatchType]:
        return _batches(self._windows, batch_size, seed, boundary=ByteTokenizer.config.eos_token_id)
