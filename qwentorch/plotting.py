"""
Render graphs from recorded training metrics with Matplotlib.
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from qwentorch.runs import EpochMetricsType, atomic_output


def plot_training(path: Path, history: list[EpochMetricsType], *, supervised: bool = False) -> None:
    """
    Plot the starting weights and each completed epoch without opening a GUI window.
    """
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    title = "Next-token prediction on instruction responses" if supervised else "Next-token prediction on the training corpus"
    figure.suptitle(title, fontsize=15, weight="bold")
    epochs = [row.epoch for row in history]
    loss = figure.add_subplot(1, 2, 1)
    accuracy = figure.add_subplot(1, 2, 2)
    loss.plot(epochs, [row.loss for row in history], color="#2459A6", marker="o", linewidth=2)
    accuracy.plot(epochs, [row.accuracy for row in history], color="#087565", marker="o", linewidth=2)
    loss.set_ylabel("Cross entropy (nats per token)")
    accuracy.set_ylabel("Correct predictions")
    accuracy.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for axis in (loss, accuracy):
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color="#D9E1EA")
        axis.spines[["top", "right"]].set_visible(False)
    with atomic_output(path) as temporary:
        figure.savefig(temporary, dpi=150)
