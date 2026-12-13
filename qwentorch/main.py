"""
Connect the project's command-line entry points to the experiment workflows and terminal interface.
"""

import sys
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path
from unicodedata import category

from rich.console import Console


def train() -> None:
    """
    Run a tiny text pretraining experiment from the command line.
    """
    _train(supervised=False)


def posttrain() -> None:
    """
    Fine-tune a saved tiny decoder on instruction and response pairs.
    """
    _train(supervised=True)


def _train(*, supervised: bool) -> None:
    from qwentorch.posttrain import POSTTRAIN_DEFAULTS
    from qwentorch.posttrain import posttrain as fine_tune
    from qwentorch.runs import EpochMetricsType, latest_checkpoint
    from qwentorch.train import TrainingConfigType, pretrain

    defaults = POSTTRAIN_DEFAULTS if supervised else TrainingConfigType()
    description = "Fine-tune a saved tiny Qwen4 text decoder." if supervised else "Pretrain the tiny Qwen4 text decoder."
    parser = ArgumentParser(description=description, formatter_class=ArgumentDefaultsHelpFormatter)
    if supervised:
        parser.add_argument("--checkpoint", type=Path, help="Starting snapshot. Omit to use the latest saved epoch.")
        parser.add_argument("--dataset", type=Path, help="JSONL file with instruction and response strings. Omit to use datasets/instructions.jsonl.")
    else:
        parser.add_argument("--dataset", type=Path, help="UTF-8 file or directory of .txt files. Omit to use datasets/example.txt.")
    parser.add_argument("--name", help="Run name after the timestamp. Derived from the dataset name by default.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Passes through the training corpus.")
    parser.add_argument("--steps", type=int, help="Total optimizer updates. Overrides --epochs, repeating the dataset as needed.")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Examples per optimizer step.")
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length, help="Maximum input tokens per example.")
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Seed for shuffling and any fresh weights.")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=defaults.device, help="Training device.")
    args = vars(parser.parse_args())
    checkpoint = args.pop("checkpoint", None)
    console = Console()

    def show_step(completed: int) -> None:
        console.print(f"Steps {completed}/{config.steps}", end="\r")

    def show_scores(row: EpochMetricsType) -> None:
        total = f"/{config.steps}" if config.steps is not None else ""
        console.print(f"Epoch {row.epoch:>3}    Steps {row.steps:>5}{total}    Loss {row.loss:.4f}    Accuracy {row.accuracy:>6.2%}")

    try:
        config = TrainingConfigType(**args)
        console.print(f"Total steps  {config.steps}" if config.steps is not None else f"Epochs  {config.epochs}")
        on_step = show_step if config.steps is not None and console.is_terminal else None
        if supervised:
            checkpoint = checkpoint or latest_checkpoint()
            console.print(f"Base checkpoint  {checkpoint}", markup=False, highlight=False)
            console.print(f"Tiny decoder on {config.device} · Response and end-token scores", style="bold")
            run = fine_tune(config, checkpoint=checkpoint, on_epoch=show_scores, on_step=on_step)
        else:
            console.print(f"Tiny decoder on {config.device} · Next-token scores on the training corpus", style="bold")
            run = pretrain(config, on_epoch=show_scores, on_step=on_step)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.error(str(error))
    console.print(f"Checkpoints  {run.model_dir}")
    console.print(f"Metrics      {run.results_dir / 'run.json'}")
    console.print(f"Graph        {run.results_dir / 'training.png'}")


def prompt() -> None:
    """
    Continue a text prompt with a saved decoder.
    """
    from qwentorch.generate import GenerationConfigType, generate
    from qwentorch.runs import latest_checkpoint, load_checkpoint

    parser = ArgumentParser(description="Continue text from a tiny decoder snapshot.", formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("text", help="Text to continue.")
    parser.add_argument("--checkpoint", type=Path, help="Snapshot file. Omit to use the latest saved epoch.")
    parser.add_argument("--compare", type=Path, help="Also show this base snapshot's prediction for the same prompt and settings.")
    parser.add_argument("--max-new-tokens", type=int, default=GenerationConfigType.max_new_tokens, help="Maximum number of new bytes.")
    parser.add_argument("--temperature", type=float, default=GenerationConfigType.temperature, help="Zero picks the highest score. Positive values sample.")
    parser.add_argument("--top-k", type=int, help="Sample only from the K highest scores.")
    parser.add_argument("--seed", type=int, default=GenerationConfigType.seed, help="Seed for sampling.")
    args = parser.parse_args()
    try:
        config = GenerationConfigType(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, seed=args.seed)
        path = args.checkpoint or latest_checkpoint()
        selected = generate(load_checkpoint(path), args.text, config)
        if args.compare is not None:
            base = selected if args.compare == path else generate(load_checkpoint(args.compare), args.text, config)
    except (ValueError, OSError, FloatingPointError) as error:
        parser.error(str(error))
    console = Console(stderr=True)

    def show(label: str, snapshot: Path, continuation: str) -> None:
        console.print(f"{label or 'Checkpoint'}  {snapshot}", markup=False, highlight=False)
        # Keep generated control bytes from acting as terminal commands.
        text = args.text + continuation
        prefix = f"{label:<10}" if label else ""
        print(prefix + "".join(ascii(char)[1:-1] if category(char) == "Cc" and char not in "\n\t" else char for char in text))

    if args.compare is not None:
        show("Base", args.compare, base)
        show("Selected", path, selected)
    else:
        show("", path, selected)


def main() -> None:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SystemExit("The app needs an interactive terminal. Use 'uv run train' or 'uv run prompt' for scripts.")

    try:
        from qwentorch.tui import run_app

        run_app()
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
