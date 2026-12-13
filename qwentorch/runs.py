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
from pickle import UnpicklingError
from struct import error as StructError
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
    Scores on every supervised next-token target, measured with the weights fixed.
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


def save_checkpoint(path: Path, model: TextDecoder, *, epoch: int, steps: int | None = None) -> None:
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
    if steps is not None:
        checkpoint["steps"] = steps
    with atomic_output(path) as temporary:
        torch.save(checkpoint, temporary)


def load_checkpoint(path: Path) -> TextDecoder:
    """
    Restore a tiny text decoder on the CPU, ready for prediction.
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, IndexError, StructError, UnpicklingError, RuntimeError) as error:
        raise ValueError(f"Cannot read checkpoint {path}.") from error
    config = TINY_CONFIG.text_config
    if not isinstance(checkpoint, dict) or checkpoint.get("tokenizer") != "utf-8-bytes" or checkpoint.get("config") != asdict(config):
        raise ValueError(f"Incompatible tokenizer or decoder configuration in {path}.")
    if not isinstance(checkpoint.get("model"), dict):
        raise ValueError(f"Missing decoder weights in checkpoint {path}.")
    model = TextDecoder(config)
    try:
        model.load_state_dict(checkpoint["model"])
    except RuntimeError as error:
        raise ValueError(f"Incompatible decoder weights in checkpoint {path}.") from error
    return model.eval()


def list_checkpoints() -> list[Path]:
    """
    Group snapshots by run, newest run first and highest numbered epoch first within each run.
    """
    candidates = []
    for directory in Path("model").glob("*"):
        if not directory.is_dir() or not re.fullmatch(r"[0-9]{8}_[0-9]{6}-.+", directory.name):
            continue
        epochs = []
        for path in directory.glob("epoch-*.pt"):
            match = re.fullmatch(r"epoch-([0-9]+)\.pt", path.name)
            if match and path.is_file():
                epochs.append((int(match[1]), path))
        if epochs:
            snapshots = [path for _, path in sorted(epochs, reverse=True)]
            # Runs can share a timestamp down to the second.
            candidates.append((directory.name[:15], snapshots[0].stat().st_mtime_ns, snapshots))
    return [path for _, _, snapshots in sorted(candidates, reverse=True) for path in snapshots]


def latest_checkpoint() -> Path:
    snapshots = list_checkpoints()
    if not snapshots:
        raise FileNotFoundError("No snapshots found under model/. Run 'uv run train' first or specify --checkpoint.")
    return snapshots[0]


def save_report(run: RunType, settings: dict[str, object], history: list[EpochMetricsType]) -> None:
    report = {"settings": settings, "metrics": [asdict(row) for row in history]}
    with atomic_output(run.results_dir / "run.json", replace=True) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
