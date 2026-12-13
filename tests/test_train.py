import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch.nn import functional
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.testing import assert_close

from qwentorch import main
from qwentorch.data import TextDataset
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.runs import create_run, load_checkpoint, save_checkpoint
from qwentorch.train import TrainingConfigType, pretrain


def test_run_names_keep_both_directories_together_without_reusing_either(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    name = "20261213_142305-red-train"
    previous = Path("results") / name
    previous.mkdir(parents=True)
    (previous / "run.json").write_text("keep")
    with patch("qwentorch.runs.datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 13, 14, 23, 5)
        first = create_run("../Red Train!")
        second = create_run("../Red Train!")
    assert first.model_dir == Path("model") / f"{name}-2"
    assert first.results_dir == Path("results") / f"{name}-2"
    assert second.model_dir.name == second.results_dir.name == f"{name}-3"
    assert (previous / "run.json").read_text() == "keep"


def test_checkpoint_reproduces_predictions_and_rejects_incompatible_settings(tmp_path: Path) -> None:
    model = TextDecoder(TINY_CONFIG.text_config).eval()
    tokens = torch.tensor([[256, 65, 66, 67]])
    expected = model(tokens, mtp_steps=1)
    path = tmp_path / "epoch-0001.pt"
    save_checkpoint(path, model, epoch=1)
    restored = load_checkpoint(path)
    assert not restored.training
    actual = restored(tokens, mtp_steps=1)
    assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    assert_close(actual.mtp_logits, expected.mtp_logits, rtol=0, atol=0)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["config"]["rope_theta"] = 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="config"):
        load_checkpoint(path)


def test_failed_save_does_not_leave_a_partial_snapshot(tmp_path: Path) -> None:
    model = TextDecoder(TINY_CONFIG.text_config)
    with patch("qwentorch.runs.torch.save", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            save_checkpoint(tmp_path / "epoch-0001.pt", model, epoch=1)
    assert not list(tmp_path.iterdir())


def test_snapshot_never_replaces_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "epoch-0001.pt"
    path.write_bytes(b"previous run")
    with pytest.raises(FileExistsError):
        save_checkpoint(path, TextDecoder(TINY_CONFIG.text_config), epoch=1)
    assert path.read_bytes() == b"previous run"


def test_pretraining_learns_and_reports_token_weighted_scores_after_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("Letters.txt")
    path.write_text("ab" * 8)
    # The last window contains only one target. It can't supply a second-token loss.
    options = TrainingConfigType(dataset=path, sequence_length=8, batch_size=2, epochs=3, seed=5)
    run = pretrain(options)
    report = json.loads((run.results_dir / "run.json").read_text())
    assert report["settings"]["seed"] == 5
    history = report["metrics"]
    assert [row["epoch"] for row in history] == [0, 1, 2, 3]
    assert history[-1]["steps"] == 6
    assert history[-1]["tokens"] == 17
    assert history[-1]["loss"] < history[0]["loss"]
    assert (run.results_dir / "training.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    snapshots = sorted(run.model_dir.glob("*.pt"))
    assert [file.name for file in snapshots] == [f"epoch-{epoch:04d}.pt" for epoch in range(1, 4)]

    (batch,) = TextDataset(path, sequence_length=8).batches(batch_size=3)
    model = load_checkpoint(snapshots[-1])
    logits = model(batch.input_ids, attention_mask=batch.attention_mask).logits
    scores = logits[batch.attention_mask]
    targets = batch.targets[batch.attention_mask]
    assert history[-1]["loss"] == pytest.approx(functional.cross_entropy(scores, targets).item())
    assert history[-1]["accuracy"] == pytest.approx((scores.argmax(-1) == targets).float().mean().item())


@pytest.mark.parametrize("command", ["train", "posttrain"])
def test_step_override_repeats_the_dataset_and_saves_a_partial_epoch(command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    # Two batches per pass. Five updates need two full passes and one more batch.
    args = [command, "--epochs", "1", "--steps", "5", "--batch-size", "1", "--sequence-length", "4"]
    if command == "train":
        Path("text.txt").write_text("abcdef")
        args.extend(["--dataset", "text.txt"])
        run = main.train
    else:
        save_checkpoint(Path("base.pt"), TextDecoder(TINY_CONFIG.text_config), epoch=3, steps=17)
        Path("pairs.jsonl").write_text('{"instruction":"A","response":"B"}\n' * 2)
        args.extend(["--dataset", "pairs.jsonl", "--checkpoint", "base.pt"])
        run = main.posttrain
    monkeypatch.setattr("sys.argv", args)
    updates = Mock(return_value=None)
    with register_optimizer_step_post_hook(updates):
        run()
    assert updates.call_count == 5
    output = capsys.readouterr().out
    assert output.index("Total steps  5") < output.index("0/5") < output.index("5/5")
    report = json.loads(next(Path("results").glob("*/run.json")).read_text())
    assert report["settings"]["steps"] == 5
    assert [row["steps"] for row in report["metrics"]] == [0, 2, 4, 5]
    snapshots = sorted(Path("model").glob("*/epoch-*.pt"))
    assert [torch.load(path, weights_only=True)["steps"] for path in snapshots] == [2, 4, 5]


@pytest.mark.parametrize("command", ["train", "posttrain"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "abc"])
def test_invalid_steps_fail_before_loading_data_or_weights(command: str, value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", [command, "--steps", value])
    with pytest.raises(SystemExit) as error:
        (main.train if command == "train" else main.posttrain)()
    assert error.value.code == 2
    assert "steps" in capsys.readouterr().err.splitlines()[-1]
    assert not list(tmp_path.iterdir())


def test_invalid_settings_and_missing_data_do_not_create_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="epochs"):
        TrainingConfigType(epochs=0)
    for rate in (0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="learning_rate"):
            TrainingConfigType(learning_rate=rate)
    with pytest.raises(FileNotFoundError):
        pretrain(TrainingConfigType(dataset=Path("missing.txt")))
    assert not list(tmp_path.iterdir())
