"""
Organize checkpoints, run metadata, and metrics under a shared timestamped run name.
"""

import json
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder


@dataclass(frozen=True)
class RunType:
    model_dir: Path
    results_dir: Path


@dataclass(frozen=True)
class EpochMetricsType:
    """
    Scores on every non-padding next-token target, measured with the weights fixed.
    """

    epoch: int
    steps: int
    tokens: int
    loss: float
    accuracy: float


def create_run(name: str) -> RunType:
    """
    Reserve a new pair of directories. A previous run may have left only one of them.
    """
    slug = re.sub("[^a-z0-9]+", "-", name.lower())[:80].strip("-") or "pretrain"
    base = f"{datetime.now():%Y%m%d_%H%M%S}-{slug}"
    model_root = Path("model")
    results_root = Path("results")
    model_root.mkdir(exist_ok=True)
    results_root.mkdir(exist_ok=True)
    attempt = 0
    while True:
        attempt += 1
        candidate = base if attempt == 1 else f"{base}-{attempt}"
        model_dir = model_root / candidate
        results_dir = results_root / candidate
        if results_dir.exists():
            continue
        try:
            model_dir.mkdir()
        except FileExistsError:
            continue
        try:
            results_dir.mkdir()
        except OSError as error:
            model_dir.rmdir()
            if isinstance(error, FileExistsError):
                continue
            raise
        return RunType(model_dir, results_dir)


@contextmanager
def atomic_output(path: Path, *, replace: bool = False) -> Generator[Path]:
    """
    Publish only a complete file. Replacing a previous report requires an explicit request.
    """
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        yield temporary
        if replace:
            temporary.replace(path)
        else:
            # Creating a hard link fails atomically if another writer reserved this name.
            path.hardlink_to(temporary)


def save_checkpoint(path: Path, model: TextDecoder, *, epoch: int) -> None:
    """
    Save the decoder weights and the settings needed to interpret them, independent of the training process.
    """
    if model.config != TINY_CONFIG.text_config:
        raise ValueError("Byte-tokenizer checkpoints require the tiny decoder configuration.")
    checkpoint = {
        "epoch": epoch,
        "config": asdict(model.config),
        "tokenizer": "utf-8-bytes",
        "model": model.state_dict(),
    }
    with atomic_output(path) as temporary:
        torch.save(checkpoint, temporary)


def load_checkpoint(path: Path) -> TextDecoder:
    """
    Restore a tiny text decoder on the CPU, ready for prediction.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = TINY_CONFIG.text_config
    if not isinstance(checkpoint, dict) or checkpoint.get("tokenizer") != "utf-8-bytes" or checkpoint.get("config") != asdict(config):
        raise ValueError(f"Incompatible tokenizer or decoder configuration in {path}.")
    model = TextDecoder(config)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def save_report(run: RunType, settings: dict[str, object], history: list[EpochMetricsType]) -> None:
    report = {"settings": settings, "metrics": [asdict(row) for row in history]}
    with atomic_output(run.results_dir / "run.json", replace=True) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
