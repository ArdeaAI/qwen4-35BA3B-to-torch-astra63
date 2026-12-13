import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional
from torch.testing import assert_close

from qwentorch.data import InstructionDataset
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.posttrain import posttrain
from qwentorch.runs import load_checkpoint, save_checkpoint
from qwentorch.train import TrainingConfigType, _training_loss


def test_instruction_bytes_are_context_and_only_the_answer_and_boundary_are_targets(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"instruction":"é?","response":" A"}\n{"instruction":"B","response":"é"}\n')
    (batch,) = InstructionDataset(path, sequence_length=6).batches(2)
    assert_close(batch.input_ids, torch.tensor([[256, 195, 169, 63, 32, 65], [256, 66, 195, 169, 256, 256]]))
    assert_close(batch.targets, torch.tensor([[-100, -100, -100, 32, 65, 256], [-100, 195, 169, 256, -100, -100]]))
    assert_close(batch.attention_mask, torch.tensor([[True] * 6, [True] * 4 + [False] * 2]))

    model = TextDecoder(TINY_CONFIG.text_config)
    output = model(batch.input_ids, attention_mask=batch.attention_mask, mtp_steps=1)
    targets = torch.tensor([32, 65, 256, 195, 169, 256])
    main = torch.cat([output.logits[0, 3:6], output.logits[1, 1:4]])
    auxiliary = torch.cat([output.mtp_logits[0][0, 2:5], output.mtp_logits[0][1, :3]])
    assert_close(_training_loss(model, batch, "cpu"), functional.cross_entropy(main, targets) + functional.cross_entropy(auxiliary, targets))


@pytest.mark.parametrize(
    "record",
    [
        "{",
        "[]",
        '{"instruction":"A"}',
        '{"instruction":" ", "response":"B"}',
        '{"instruction":"A","response":42}',
        '{"instruction":"é","response":"B"}',
        r'{"instruction":"A","response":"\ud800"}',
    ],
)
def test_invalid_or_oversized_pairs_identify_the_source_line(tmp_path: Path, record: str) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"instruction":"A","response":"B"}\n' + record + "\n")
    with pytest.raises(ValueError, match="pairs.jsonl:2"):
        InstructionDataset(path, sequence_length=3)


def test_posttraining_scores_the_original_checkpoint_then_saves_separate_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    base = Path("base.pt")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        save_checkpoint(base, TextDecoder(TINY_CONFIG.text_config), epoch=5)
    original = base.read_bytes()
    path = Path("pairs.jsonl")
    path.write_text('{"instruction":"A?","response":"B"}\n{"instruction":"Longer?","response":"BC"}\n')
    run = posttrain(TrainingConfigType(dataset=path, epochs=2, batch_size=1), checkpoint=base)
    assert base.read_bytes() == original
    assert (run.results_dir / "training.png").is_file()
    report = json.loads((run.results_dir / "run.json").read_text())
    assert report["settings"]["checkpoint"] == str(base)
    assert report["settings"]["stage"] == "posttrain"
    history = report["metrics"]
    assert [row["steps"] for row in history] == [0, 2, 4]
    assert history[-1]["loss"] < history[0]["loss"]
    assert len(list(run.model_dir.glob("*.pt"))) == 2
    (batch,) = InstructionDataset(path, sequence_length=32).batches(2)
    scored = batch.targets != -100
    for snapshot, row in [(base, history[0]), (run.model_dir / "epoch-0002.pt", history[-1])]:
        model = load_checkpoint(snapshot)
        scores = model(batch.input_ids, attention_mask=batch.attention_mask).logits[scored]
        assert row["tokens"] == 5
        assert row["loss"] == pytest.approx(functional.cross_entropy(scores, batch.targets[scored]).item())
        assert row["accuracy"] == pytest.approx((scores.argmax(-1) == batch.targets[scored]).float().mean().item())


def test_missing_checkpoint_never_starts_a_fresh_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        posttrain(TrainingConfigType(), checkpoint=Path("missing.pt"))
    assert not list(tmp_path.iterdir())
