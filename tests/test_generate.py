from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from qwentorch.generate import GenerationConfigType, generate
from qwentorch.main import prompt
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder, TextOutputType
from qwentorch.runs import latest_checkpoint, load_checkpoint, save_checkpoint


def test_generation_reads_the_last_position_and_stops_at_the_boundary() -> None:
    config = replace(TINY_CONFIG.text_config, max_position_embeddings=4)
    model = TextDecoder(config)
    predictions = iter([195, 169, config.eos_token_id])
    prefixes = []

    def predict(input_ids: Tensor) -> TextOutputType:
        assert torch.is_inference_mode_enabled()
        assert not model.training
        prefixes.append(input_ids[0].tolist())
        scores = torch.zeros(1, input_ids.size(1), config.vocab_size)
        scores[0, :-1, 0] = 10
        scores[0, -1, next(predictions)] = 10
        scores[0, -1, TINY_CONFIG.image_token_id] = 20
        return TextOutputType(scores)

    with patch.object(model, "forward", side_effect=predict):
        assert generate(model, "cat") == "é"
    assert model.training
    assert prefixes == [[256, 99, 97, 116], [99, 97, 116, 195], [97, 116, 195, 169]]


@torch.no_grad()
def _constant_decoder(*tokens: int) -> TextDecoder:
    model = TextDecoder(TINY_CONFIG.text_config).eval()
    for parameter in model.parameters():
        parameter.zero_()
    model.embed_tokens.weight.fill_(1)
    model.lm_head.weight[list(tokens), 0] = 1
    return model


def test_a_partial_utf8_character_at_the_token_limit_stays_visible() -> None:
    model = _constant_decoder(195)
    assert generate(model, "", GenerationConfigType(max_new_tokens=1)) == r"\xc3"


def test_sampling_respects_top_k_and_uses_a_local_seed() -> None:
    model = _constant_decoder(65, 66)
    settings = GenerationConfigType(max_new_tokens=12, temperature=0.8, top_k=2, seed=7)
    state = torch.get_rng_state()
    first = generate(model, "Hi", settings)
    assert len(first) == 12 and set(first) == {"A", "B"}
    assert generate(model, "Hi", settings) == first
    assert generate(model, "Hi", replace(settings, seed=11)) != first
    assert torch.equal(state, torch.get_rng_state())


def test_sampling_options_require_valid_ranges() -> None:
    for temperature in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="temperature"):
            GenerationConfigType(temperature=temperature)
    for top_k in (0, 258):
        with pytest.raises(ValueError, match="top_k"):
            GenerationConfigType(top_k=top_k)
    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfigType(max_new_tokens=0)
    with pytest.raises(ValueError, match="seed"):
        GenerationConfigType(seed=-1)


def test_checkpoint_selection_uses_the_latest_run_and_numeric_epoch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    latest = Path("model/20261213_110000-new/epoch-10000.pt")
    for path in (latest, latest.with_name("epoch-9999.pt"), Path("model/20261212_110000-old/epoch-0005.pt"), Path("model/20261213_120000-empty/epoch-invalid.pt")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert latest_checkpoint() == latest
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(latest)
    latest.write_bytes(b"bad checkpoint")
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(latest)


def test_prompt_command_uses_the_latest_or_an_explicit_epoch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["prompt", "[red]", "--max-new-tokens", "2"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as error:
        prompt()
    assert error.value.code == 2
    assert "uv run train" in capsys.readouterr().err
    assert not Path("model").exists()

    directory = Path("model/20261213_110000-story")
    directory.mkdir(parents=True)
    first = directory / "epoch-0001.pt"
    save_checkpoint(first, _constant_decoder(65), epoch=1)
    save_checkpoint(directory / "epoch-0002.pt", _constant_decoder(66), epoch=2)
    prompt()
    assert capsys.readouterr().out == "[red]BB\n"
    monkeypatch.setattr("sys.argv", [*args, "--checkpoint", str(first)])
    prompt()
    assert capsys.readouterr().out == "[red]AA\n"


def test_generated_controls_are_escaped_for_terminal_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "control.pt"
    save_checkpoint(path, _constant_decoder(27), epoch=1)
    monkeypatch.setattr("sys.argv", ["prompt", "👩‍💻", "--checkpoint", str(path), "--max-new-tokens", "1"])
    prompt()
    assert capsys.readouterr().out == "👩‍💻\\x1b\n"


def test_compare_uses_the_same_text_and_generation_settings_for_both_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = tmp_path / "base.pt"
    tuned = tmp_path / "tuned.pt"
    save_checkpoint(base, _constant_decoder(65), epoch=4)
    save_checkpoint(tuned, _constant_decoder(66), epoch=1)
    monkeypatch.setattr("sys.argv", ["prompt", "Q?", "--checkpoint", str(tuned), "--compare", str(base), "--max-new-tokens", "2"])
    prompt()
    output = capsys.readouterr()
    assert output.out.splitlines() == ["Base      Q?AA", "Selected  Q?BB"]
    assert "base.pt" in output.err and "tuned.pt" in output.err
