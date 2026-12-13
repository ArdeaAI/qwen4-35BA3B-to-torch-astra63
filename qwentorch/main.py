"""
Connect the project's command-line entry points to the experiment workflows and terminal interface.
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

from rich.console import Console


def train() -> None:
    """
    Run a tiny text pretraining experiment from the command line.
    """
    from qwentorch.runs import EpochMetricsType
    from qwentorch.train import TrainingConfigType, pretrain

    parser = ArgumentParser(description="Pretrain the tiny Qwen4 text decoder.", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=Path, help="UTF-8 file or directory of .txt files. Omit to use datasets/example.txt.")
    parser.add_argument("--name", help="Run name after the timestamp. Defaults to the dataset name.")
    parser.add_argument("--epochs", type=int, default=TrainingConfigType.epochs, help="Passes through the training corpus.")
    parser.add_argument("--batch-size", type=int, default=TrainingConfigType.batch_size, help="Windows per optimizer step.")
    parser.add_argument("--sequence-length", type=int, default=TrainingConfigType.sequence_length, help="Tokens per window.")
    parser.add_argument("--learning-rate", type=float, default=TrainingConfigType.learning_rate, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=TrainingConfigType.seed, help="Seed for model initialization and window order.")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=TrainingConfigType.device, help="Training device.")
    args = parser.parse_args()
    console = Console()

    def show_scores(row: EpochMetricsType) -> None:
        console.print(f"Epoch {row.epoch:>3}    Steps {row.steps:>5}    Loss {row.loss:.4f}    Accuracy {row.accuracy:>6.2%}")

    try:
        config = TrainingConfigType(**vars(args))
        console.print(f"Tiny decoder on {config.device} · Next-token scores on the training corpus", style="bold")
        run = pretrain(config, on_epoch=show_scores)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.error(str(error))
    console.print(f"Checkpoints  {run.model_dir}")
    console.print(f"Metrics      {run.results_dir / 'run.json'}")
    console.print(f"Graph        {run.results_dir / 'training.png'}")


def main() -> None:
    print("Hello world!")


if __name__ == "__main__":
    main()
