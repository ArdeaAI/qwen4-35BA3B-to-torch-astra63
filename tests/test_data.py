import random
from pathlib import Path

import pytest
import torch
from torch.nn import functional
from torch.testing import assert_close

from qwentorch.data import ByteTokenizer, Qwen4Tokenizer, TextDataset
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder


def test_tiny_tokenizer_preserves_utf8_and_reserves_nontext_ids() -> None:
    tokenizer = ByteTokenizer()
    assert tokenizer.encode("Aé") == [65, 195, 169]
    text = "\x00Hi, 世界! 🐦\r\n<|image_pad|>"
    tokens = tokenizer.encode(text)
    assert tokenizer.decode(tokens) == text
    assert max(tokens) < TINY_CONFIG.text_config.eos_token_id
    with pytest.raises(ValueError):
        tokenizer.decode([TINY_CONFIG.image_token_id])
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode([195])


def test_full_tokenizer_rejects_an_unrelated_vocabulary(tmp_path: Path) -> None:
    vocabulary = tmp_path / "tiktoken.model"
    vocabulary.write_bytes(b"YQ== 0\n")
    with pytest.raises(ValueError, match="SHA-256"):
        Qwen4Tokenizer(vocabulary)


def test_windows_cover_each_target_once_including_the_document_boundary(tmp_path: Path) -> None:
    path = tmp_path / "letters.txt"
    path.write_bytes(b"ABCD")
    dataset = TextDataset(path, sequence_length=3)
    (batch,) = dataset.batches(batch_size=2)
    # C is the first window's last target and the second window's first input.
    assert_close(batch.input_ids, torch.tensor([[256, 65, 66], [67, 68, 256]]))
    assert_close(batch.targets, torch.tensor([[65, 66, 67], [68, 256, -100]]))
    assert_close(batch.attention_mask, torch.tensor([[True, True, True], [True, True, False]]))


def test_files_stay_separate_in_sorted_order_and_keep_the_final_batch(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_bytes(b"B")
    (tmp_path / "a.txt").write_bytes(b"A\r\n")
    (tmp_path / "c.txt").write_bytes(b"C")
    (tmp_path / "notes.bin").write_bytes(b"\xff")
    (tmp_path / "archive.txt").mkdir()
    first, last = TextDataset(tmp_path, sequence_length=4).batches(batch_size=2)
    assert_close(first.input_ids, torch.tensor([[256, 65, 13, 10], [256, 66, 256, 256]]))
    assert_close(first.targets, torch.tensor([[65, 13, 10, 256], [66, 256, -100, -100]]))
    assert_close(last.targets, torch.tensor([[67, 256, -100, -100]]))


def test_seed_replays_a_shuffled_epoch_without_changing_global_rngs(tmp_path: Path) -> None:
    path = tmp_path / "alphabet.txt"
    path.write_bytes(b"abcdefghijklmnopqrstuvwxyz")
    dataset = TextDataset(path, sequence_length=3)
    python_state = random.getstate()
    torch_state = torch.get_rng_state()

    def order(seed: int | None) -> list[int]:
        return [target for batch in dataset.batches(batch_size=2, seed=seed) for target in batch.targets[:, 0].tolist()]

    first = order(4)
    assert first == order(4)
    assert first != order(5)
    assert sorted(first) == order(None)
    assert random.getstate() == python_state
    assert_close(torch.get_rng_state(), torch_state)


def test_default_corpus_is_created_once_and_feeds_the_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = TextDataset(sequence_length=16)
    path = tmp_path / "datasets" / "example.txt"
    assert path.is_file()
    batch = next(dataset.batches(batch_size=2))
    model = TextDecoder(TINY_CONFIG.text_config)
    output = model(batch.input_ids, attention_mask=batch.attention_mask, mtp_steps=1)
    main = functional.cross_entropy(output.logits.transpose(1, 2), batch.targets)
    auxiliary = functional.cross_entropy(output.mtp_logits[0].transpose(1, 2), batch.targets[:, 1:])
    assert torch.isfinite(main + auxiliary)
    path.write_bytes(b"Z")
    (custom,) = TextDataset(sequence_length=2).batches(batch_size=1)
    assert path.read_bytes() == b"Z"
    assert_close(custom.targets, torch.tensor([[90, 256]]))


def test_invalid_dataset_and_batch_sizes_fail_clearly(tmp_path: Path) -> None:
    path = tmp_path / "data.txt"
    with pytest.raises(FileNotFoundError):
        TextDataset(path, sequence_length=8)
    with pytest.raises(ValueError, match="txt"):
        TextDataset(tmp_path, sequence_length=8)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        TextDataset(path, sequence_length=8)
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        TextDataset(path, sequence_length=8)
    path.write_bytes(b"ABC")
    for length in (False, True, 0, TINY_CONFIG.text_config.max_position_embeddings + 1):
        with pytest.raises(ValueError, match="sequence_length"):
            TextDataset(path, sequence_length=length)
    for size in (True, 0, -1):
        with pytest.raises(ValueError, match="batch_size"):
            list(TextDataset(path, sequence_length=2).batches(batch_size=size))
