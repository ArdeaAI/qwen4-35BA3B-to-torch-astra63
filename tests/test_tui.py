import json
from pathlib import Path
from unittest.mock import patch

import pytatui as tui
import pytest

from qwentorch import main
from qwentorch import tui as app
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.runs import save_checkpoint


def _play(*keys: tui.KeyCode) -> list[str]:
    """
    Record what the user sees before each keystroke, using Ratatui's in-memory terminal.
    """
    terminal = tui.Terminal.with_backend(tui.TestBackend(80, 16))
    events = iter(keys)
    screens = []

    def read() -> tui.Event:
        buffer = terminal.backend().buffer
        screens.append("\n".join(buffer.get_string(0, y, 80) for y in range(16)))
        return tui.Event.key(next(events))

    with patch.object(tui, "poll", return_value=True), patch.object(tui, "read", read), pytest.raises(SystemExit) as exit_app:
        app.App(terminal).run()
    assert exit_app.value.code == 0
    assert len(screens) == len(keys)
    return screens


def test_training_requires_confirmation_and_uses_the_chosen_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    key = tui.KeyCode
    _play(key.enter(), key.backspace(), key.char("q"))
    assert not list(tmp_path.iterdir())

    Path("short.txt").write_text("Train on this.")
    screens = _play(
        key.enter(),
        key.down(),
        key.char(" "),
        *map(key.char, "short.txt"),
        key.enter(),
        key.down(),
        key.enter(),
        key.backspace(),
        key.char("1"),
        key.enter(),
        key.up(),
        key.up(),
        key.enter(),
        key.char("q"),
    )
    report = json.loads(next(Path("results").glob("*-short/run.json")).read_text())
    assert report["settings"]["dataset"] == "short.txt"
    assert report["settings"]["steps"] is None
    assert [row["epoch"] for row in report["metrics"]] == [0, 1]
    assert "training.png" in screens[-1]
    assert "epoch-0001.pt" in _play(key.down(), key.enter(), key.char("q"))[-1]


@pytest.mark.parametrize("fine_tune", [False, True])
def test_steps_are_validated_shown_and_optional_in_both_training_menus(fine_tune: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    key = tui.KeyCode
    start = [key.enter()]
    if fine_tune:
        base = Path("model/20261213_120000-example/epoch-0001.pt")
        base.parent.mkdir(parents=True)
        base.touch()
        start = [key.up(), key.enter(), key.enter()]
    set_steps = [*start, key.up(), key.enter(), *map(key.char, "37"), key.enter()]
    confirm = [key.down(), key.enter(), key.char("q")]
    with patch.object(app.App, "_run_training") as train:
        screens = _play(*set_steps, key.enter(), key.char("x"), key.enter(), key.enter(), *confirm)
        assert any("positive whole number of steps" in screen for screen in screens)
        assert "Steps      37" in screens[-3]
        assert "overridden" in screens[-3]
        assert train.call_args.args[0].steps == 37

        screens = _play(*set_steps, key.enter(), key.backspace(), key.backspace(), key.enter(), *confirm)
        assert "Use epochs" in screens[-3]
        config = train.call_args.args[0]
        assert config.steps is None
        assert config.epochs == (16 if fine_tune else 8)


def test_prompt_uses_the_selected_epoch_and_edits_literal_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = Path("model/20261213_120000-example/epoch-0001.pt")
    first.parent.mkdir(parents=True)
    first.touch()
    first.with_name("epoch-0002.pt").touch()
    key = tui.KeyCode
    with patch.object(app, "load_checkpoint") as load, patch.object(app, "generate", return_value="\x1b[2J") as generate:
        screens = _play(
            key.down(),
            key.char(" "),
            key.down(),
            key.enter(),
            *map(key.char, "q é!"),
            key.backspace(),
            key.enter(),
            key.char("q"),
        )
    load.assert_called_once_with(first)
    generate.assert_called_once_with(load.return_value, "q é")
    assert r"q é\x1b[2J" in screens[-1]


def test_empty_and_unreadable_snapshots_allow_returning_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    key = tui.KeyCode
    screens = _play(key.down(), key.enter(), key.backspace(), key.char("q"))
    assert "No snapshots" in screens[-2]
    assert "Pretrain" in screens[-1]
    broken = Path("model/20261213_120000-example/epoch-0001.pt")
    broken.parent.mkdir(parents=True)
    broken.touch()
    screens = _play(key.down(), key.enter(), key.enter(), key.backspace(), key.backspace(), key.char("q"))
    assert "Cannot read checkpoint" in screens[-3]
    assert "Pretrain" in screens[-1]


def test_app_requires_an_interactive_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="interactive terminal"):
        main.main()


def test_fine_tuning_uses_the_selected_snapshot_and_preserves_local_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = Path("model/20261213_120000-example/epoch-0001.pt")
    first.parent.mkdir(parents=True)
    save_checkpoint(first, TextDecoder(TINY_CONFIG.text_config), epoch=1)
    first.with_name("epoch-0002.pt").touch()
    dataset = Path("datasets/instructions.jsonl")
    dataset.parent.mkdir()
    record = '{"instruction":"A","response":"B"}\n'
    dataset.write_text(record)
    key = tui.KeyCode
    screens = _play(
        key.up(),
        key.enter(),
        key.down(),
        key.enter(),
        key.up(),
        key.up(),
        key.enter(),
        key.backspace(),
        key.backspace(),
        key.char("1"),
        key.enter(),
        key.down(),
        key.down(),
        key.enter(),
        key.backspace(),
        key.char("q"),
    )
    assert "Training complete" in screens[-2]
    assert "Prompt a snapshot" in screens[-1]
    assert dataset.read_text() == record
    report = json.loads(next(Path("results").glob("*/run.json")).read_text())
    assert report["settings"]["checkpoint"] == str(first)
    assert report["settings"]["steps"] is None
    assert report["settings"]["epochs"] == 1
    assert report["metrics"][-1]["tokens"] == 2
