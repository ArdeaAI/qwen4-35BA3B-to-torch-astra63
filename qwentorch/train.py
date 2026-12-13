"""
Train the text decoder on next-token targets and score each epoch, including a partial last one.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import count
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional

from qwentorch.data import BatchType, InstructionDataset, TextDataset
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.plotting import plot_training
from qwentorch.runs import EpochMetricsType, RunType, create_run, save_checkpoint, save_report


@dataclass(frozen=True, kw_only=True)
class TrainingConfigType:
    dataset: Path | None = None
    name: str | None = None
    epochs: int = 8
    steps: int | None = None
    batch_size: int = 4
    sequence_length: int = 32
    learning_rate: float = 0.003
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.steps is not None and (type(self.steps) is not int or self.steps < 1):
            raise ValueError("steps must be a positive integer.")
        for name, value in (("epochs", self.epochs), ("batch_size", self.batch_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be a nonnegative signed 64-bit integer.")
        if self.device not in ("cpu", "mps", "cuda"):
            raise ValueError("Choose cpu, mps or cuda for the training device.")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable on this machine.")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable on this machine.")


def _training_loss(model: TextDecoder, batch: BatchType, device: str) -> Tensor:
    """
    Give equal weight to next-token prediction and one auxiliary prediction when a second target exists.
    """
    # A one-token tail has no auxiliary labels. Averaging a fully ignored loss would produce NaN.
    has_second_target = bool((batch.targets[:, 1:] != -100).any())
    output = model(batch.input_ids.to(device), attention_mask=batch.attention_mask.to(device), mtp_steps=int(has_second_target))
    targets = batch.targets.to(device)
    loss = functional.cross_entropy(output.logits.transpose(1, 2), targets)
    if has_second_target:
        loss = loss + functional.cross_entropy(output.mtp_logits[0].transpose(1, 2), targets[:, 1:])
    return loss


@torch.no_grad()
def _score(model: TextDecoder, dataset: TextDataset | InstructionDataset, config: TrainingConfigType, epoch: int, steps: int) -> EpochMetricsType:
    """
    Score the same examples before and after each epoch. Instructions remain visible but have no targets.
    """
    model.eval()
    loss_sum = 0.0
    correct = 0
    tokens = 0
    for batch in dataset.batches(config.batch_size):
        targets = batch.targets.to(config.device)
        output = model(batch.input_ids.to(config.device), attention_mask=batch.attention_mask.to(config.device))
        loss_sum += functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum").item()
        correct += int((output.logits.argmax(-1) == targets).sum().item())
        tokens += int((batch.targets != -100).sum().item())
    if not isfinite(loss_sum):
        raise FloatingPointError(f"Non-finite next-token loss after step {steps}.")
    return EpochMetricsType(epoch, steps, tokens, loss_sum / tokens, correct / tokens)


def pretrain(
    config: TrainingConfigType,
    *,
    on_epoch: Callable[[EpochMetricsType], None] | None = None,
    on_step: Callable[[int], None] | None = None,
) -> RunType:
    """
    Train a fresh tiny text decoder and save all snapshots under the same run name.
    """
    dataset = TextDataset(config.dataset, sequence_length=config.sequence_length)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(config.seed)
        model = TextDecoder(TINY_CONFIG.text_config)
    return fit(model, dataset, config, on_epoch=on_epoch, on_step=on_step)


def fit(
    model: TextDecoder,
    dataset: TextDataset | InstructionDataset,
    config: TrainingConfigType,
    *,
    checkpoint: Path | None = None,
    on_epoch: Callable[[EpochMetricsType], None] | None = None,
    on_step: Callable[[int], None] | None = None,
) -> RunType:
    """
    Start a new optimizer and measure the supplied weights at epoch zero before any updates.
    A step target replaces the epoch limit. Score and save the final update even mid-epoch.
    """
    model.to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    default_name = dataset.source.stem if checkpoint is None else f"sft-{dataset.source.stem}"
    run = create_run(config.name or default_name)
    settings = asdict(config) | {"dataset": str(dataset.source), "model": "tiny", "optimizer": "AdamW"}
    settings["stage"] = "pretrain" if checkpoint is None else "posttrain"
    if checkpoint is not None:
        settings["checkpoint"] = str(checkpoint)
    history: list[EpochMetricsType] = []
    steps = 0

    epochs = range(config.epochs + 1) if config.steps is None else count()
    for epoch in epochs:
        if epoch:
            model.train()
            for batch in dataset.batches(config.batch_size, seed=config.seed + epoch - 1):
                optimizer.zero_grad(set_to_none=True)
                loss = _training_loss(model, batch, config.device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {steps + 1}.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                if on_step is not None:
                    on_step(steps)
                if steps == config.steps:
                    break

        metrics = _score(model, dataset, config, epoch, steps)
        if epoch:
            save_checkpoint(run.model_dir / f"epoch-{epoch:04d}.pt", model, epoch=epoch, steps=steps)
        history.append(metrics)
        save_report(run, settings, history)
        if on_epoch is not None:
            on_epoch(metrics)
        if steps == config.steps:
            break

    plot_training(run.results_dir / "training.png", history, supervised=checkpoint is not None)
    return run
