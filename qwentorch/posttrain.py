"""
Fine-tune a pretrained model on supervised instruction and response pairs.
"""

from collections.abc import Callable
from pathlib import Path

from qwentorch.data import InstructionDataset
from qwentorch.model.config import TINY_CONFIG
from qwentorch.runs import EpochMetricsType, RunType, load_checkpoint
from qwentorch.train import TrainingConfigType, fit

POSTTRAIN_DEFAULTS = TrainingConfigType(sequence_length=TINY_CONFIG.text_config.max_position_embeddings, epochs=16)


def posttrain(
    config: TrainingConfigType,
    *,
    checkpoint: Path,
    on_epoch: Callable[[EpochMetricsType], None] | None = None,
    on_step: Callable[[int], None] | None = None,
) -> RunType:
    """
    Fine-tune a saved decoder in a separate run. The instruction provides context for response and end-token predictions.
    """
    model = load_checkpoint(checkpoint)
    dataset = InstructionDataset(config.dataset, sequence_length=config.sequence_length)
    return fit(model, dataset, config, checkpoint=checkpoint, on_epoch=on_epoch, on_step=on_step)
