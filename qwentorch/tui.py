"""
Provide keyboard navigation for training runs and prompting through Ratatui.
"""

import os
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unicodedata import category

import pytatui as tui

from qwentorch.generate import generate
from qwentorch.posttrain import POSTTRAIN_DEFAULTS, posttrain
from qwentorch.runs import EpochMetricsType, list_checkpoints, load_checkpoint
from qwentorch.train import TrainingConfigType, pretrain


def _single_line(text: str) -> str:
    """
    Keep model output, paths and errors from sending control sequences to the terminal.
    """
    return "".join(ascii(char)[1:-1] if category(char) in {"Cc", "Cs"} else char for char in text)


class App:
    def __init__(self, terminal: tui.Terminal) -> None:
        self.terminal = terminal

    def _draw(self, title: str, help_text: str, render: Callable[[tui.Frame, tui.Rect], None]) -> bool:
        visible = False

        def draw(frame: tui.Frame) -> None:
            nonlocal visible
            area = frame.area
            if area.width < 48 or area.height < 10:
                frame.render_widget(tui.Paragraph.from_string("Resize to 48 x 10 or larger").wrap(), area)
                return
            visible = True
            border = tui.Block().bordered().border_type(tui.BorderType.Rounded).padding(left=1, right=1)
            border = border.title(f" Qwen4  /  {title} ").border_style(tui.Style().cyan()).title_style(tui.Style().bold())
            frame.render_widget(border, area)
            inner = border.inner(area)
            footer = tui.Paragraph.from_string(help_text).style(tui.Style().cyan()).wrap()
            height = footer.line_count(inner.width)
            frame.render_widget(footer, tui.Rect(inner.x, inner.bottom - height, inner.width, height))
            render(frame, tui.Rect(inner.x, inner.y + 1, inner.width, inner.height - height - 2))

        self.terminal.draw(draw)
        return visible

    def _key(self, title: str, help_text: str, render: Callable[[tui.Frame, tui.Rect], None], *, editing: bool = False) -> tui.KeyEvent:
        visible = self._draw(title, help_text, render)
        while True:
            # Return to Python regularly so a terminal interrupt can unwind the context manager.
            if not tui.poll(100):
                continue
            event = tui.read()
            if event.as_resize_event():
                visible = self._draw(title, help_text, render)
            key = event.as_key_event()
            if key is None or key.is_release():
                continue
            if key.ctrl and key.code == "c":
                raise KeyboardInterrupt
            if key.code == "q" and not editing:
                raise SystemExit(0)
            if visible:
                return key

    def _menu(self, title: str, description: str, choices: list[str], selected: int = 0) -> int | None:
        items = tui.List([tui.ListItem(_single_line(choice)) for choice in choices])
        items = items.highlight_symbol("› ").highlight_style(tui.Style().bold().cyan().reversed())
        state = tui.ListState()

        def render(frame: tui.Frame, area: tui.Rect) -> None:
            frame.render_widget(tui.Paragraph.from_string(description), area)
            frame.render_stateful_list(items, tui.Rect(area.x, area.y + 2, area.width, area.height - 2), state)

        while True:
            state.select(selected)
            key = self._key(title, "↑↓ Move   Enter/Space Select   Backspace Back   q Quit", render)
            if key.code in ("Backspace", "Esc", "Left"):
                return None
            if key.code in ("Enter", " "):
                return selected
            if key.code in ("Up", "Down"):
                selected = (selected + (1 if key.code == "Down" else -1)) % len(choices)

    def _edit(self, title: str, hint: str, initial: str) -> str | None:
        state = tui.TextState(initial)
        state.focus()
        description = tui.Paragraph.from_string(_single_line(hint)).wrap()

        def render(frame: tui.Frame, area: tui.Rect) -> None:
            height = min(description.line_count(area.width), area.height - 2)
            frame.render_widget(description, tui.Rect(area.x, area.y, area.width, height))
            field = tui.Rect(area.x + 2, area.y + height + 1, area.width - 2, 1)
            frame.render_widget(tui.Paragraph.from_string("›").style(tui.Style().cyan()), tui.Rect(area.x, field.y, 1, 1))
            cursor = tui.Line.raw(state.value()[: state.cursor_pos]).width()
            offset = max(0, cursor - field.width + 1)
            frame.render_widget(tui.Paragraph.from_string(state.value()).scroll(x=offset).style(tui.Style().yellow()), field)
            frame.set_cursor(field.x + cursor - offset, field.y)

        while True:
            key = self._key(title, "←→ Move   Backspace Delete   Enter Accept   Esc Cancel", render, editing=True)
            if key.code == "Esc":
                return None
            if key.code == "Enter":
                return state.value()
            state.handle_key(key)

    def _message(self, title: str, text: str, *, repeat: bool = False) -> bool:
        paragraph = tui.Paragraph.from_string(text).wrap(trim=False)
        offset = 0

        def render(frame: tui.Frame, area: tui.Rect) -> None:
            nonlocal offset
            offset = min(offset, max(0, paragraph.line_count(area.width) - area.height))
            frame.render_widget(paragraph.scroll(y=offset), area)

        help_text = "↑↓ Scroll   Enter Edit prompt   Backspace Back   q Quit" if repeat else "↑↓ Scroll   Enter/Backspace Back   q Quit"
        while True:
            key = self._key(title, help_text, render)
            if key.code in ("Backspace", "Esc", "Left"):
                return False
            if key.code in ("Enter", " "):
                return True
            if key.code in ("Up", "Down"):
                offset = max(0, offset + (1 if key.code == "Down" else -1))

    def _progress(self, title: str, text: str) -> None:
        def render(frame: tui.Frame, area: tui.Rect) -> None:
            frame.render_widget(tui.Paragraph.from_string(text).wrap(), area)

        self._draw(title, "Ctrl-C Interrupt", render)

    def _train(self, checkpoint: Path | None = None) -> bool:
        """
        Return to the home menu after a completed run, or to the previous menu on cancellation.
        """
        if checkpoint is None:
            config = TrainingConfigType()
            title = "Pretrain"
            description = f"Fresh tiny decoder on {config.device.upper()}"
            default_dataset = "datasets/example.txt"
            hint = "UTF-8 file or directory. Leave blank for the example."
        else:
            config = POSTTRAIN_DEFAULTS
            title = "Fine-tune"
            description = _single_line(f"{checkpoint.name}    {checkpoint.parent.name}")
            default_dataset = "datasets/instructions.jsonl"
            hint = "JSONL file of instruction and response pairs. Leave blank for the example."
        selected = 0
        while True:
            dataset = str(config.dataset) if config.dataset else ""
            epoch_label = str(config.epochs) if config.steps is None else f"{config.epochs} (overridden)"
            choices = ["Start training", f"Dataset    {dataset or default_dataset}", f"Epochs     {epoch_label}", f"Steps      {config.steps or 'Use epochs'}"]
            choice = self._menu(title, description, choices, selected)
            if choice is None:
                return False
            selected = choice
            try:
                if choice == 1:
                    path = self._edit("Dataset", hint, dataset)
                    if path is not None:
                        config = replace(config, dataset=Path(path) if path else None)
                elif choice == 2:
                    epochs = self._edit("Epochs", "Passes through the training text. Setting epochs clears the step override.", str(config.epochs))
                    if epochs is not None:
                        if not epochs.isdecimal():
                            raise ValueError("Enter a positive whole number of epochs.")
                        config = replace(config, epochs=int(epochs), steps=None)
                elif choice == 3:
                    steps = self._edit("Steps", "Total optimizer updates. Leave blank to use epochs.", str(config.steps or ""))
                    if steps is not None:
                        if steps and not steps.isdecimal():
                            raise ValueError("Enter a positive whole number of steps.")
                        config = replace(config, steps=int(steps) if steps else None)
                else:
                    self._run_training(config, checkpoint)
                    return True
            except (ValueError, OSError, FloatingPointError) as error:
                self._message("Training error", _single_line(str(error)))

    def _run_training(self, config: TrainingConfigType, checkpoint: Path | None) -> None:
        title = "Training" if checkpoint is None else "Fine-tuning"
        columns = "Epoch   Steps      Loss   Accuracy"
        scores: list[str] = []

        def show_progress(completed: int) -> None:
            total = f"{config.steps} steps" if config.steps is not None else str(config.epochs)
            table = "\n".join(reversed(scores))
            self._progress(f"{title}   {completed} / {total}", f"{columns}\n{table}")

        def on_epoch(row: EpochMetricsType) -> None:
            scores.append(f"{row.epoch:>5}  {row.steps:>6}  {row.loss:>8.4f}  {row.accuracy:>9.2%}")
            show_progress(row.steps if config.steps is not None else row.epoch)

        on_step = show_progress if config.steps is not None else None
        if checkpoint is None:
            self._progress(title, "Scoring the untrained decoder…")
            run = pretrain(config, on_epoch=on_epoch, on_step=on_step)
        else:
            self._progress(title, "Scoring the base decoder on the responses…")
            run = posttrain(config, checkpoint=checkpoint, on_epoch=on_epoch, on_step=on_step)
        paths = f"Checkpoints   {run.model_dir}\nMetrics       {run.results_dir}/run.json\nGraph         {run.results_dir}/training.png"
        summary = reversed(scores) if config.steps is not None else scores
        self._message("Training complete", "\n".join([paths, "", columns, *summary]))

    def _snapshots(self, *, fine_tune: bool) -> None:
        title = "Fine-tune" if fine_tune else "Prompt"
        try:
            snapshots = list_checkpoints()
        except OSError as error:
            self._message("Snapshot error", _single_line(str(error)))
            return
        if not snapshots:
            self._message(title, "No snapshots in model/. Choose Pretrain to create one.")
            return
        choices = [f"{path.name}    {path.parent.name}" for path in snapshots]
        selected = 0
        prompt = ""
        while True:
            choice = self._menu(title, "Select a snapshot, newest run first", choices, selected)
            if choice is None:
                return
            selected = choice
            if fine_tune:
                if self._train(snapshots[choice]):
                    return
                continue
            try:
                model = load_checkpoint(snapshots[choice])
                while True:
                    text = self._edit("Text to continue", choices[choice], prompt)
                    if text is None:
                        break
                    prompt = text
                    self._progress("Predicting", _single_line(choices[choice]))
                    continuation = generate(model, prompt)
                    result = "\n".join(_single_line(line) for line in (prompt + continuation).split("\n"))
                    if not continuation:
                        result += "\n\nEnd of text. The decoder stopped immediately."
                    if not self._message("Prediction", f"{_single_line(choices[choice])}\n\n{result}", repeat=True):
                        break
            except (ValueError, OSError, FloatingPointError) as error:
                self._message("Prompt error", _single_line(str(error)))

    def run(self) -> None:
        selected = 0
        while True:
            choice = self._menu("Tiny text decoder", "Train on local text or continue a prompt.", ["Pretrain", "Prompt a snapshot", "Fine-tune a snapshot"], selected)
            if choice is None:
                continue
            selected = choice
            if choice == 0:
                self._train()
            else:
                self._snapshots(fine_tune=choice == 2)


def run_app() -> None:
    """
    Render inline so the terminal keeps its normal scrollback and mouse behavior.
    """
    try:
        with tui.Terminal(inline_height=16) as terminal:
            if os.name == "posix":
                import termios

                # Crossterm's raw mode disables signals. Keep Ctrl-C effective even inside PyTorch.
                settings = termios.tcgetattr(sys.stdin)
                settings[3] |= termios.ISIG
                termios.tcsetattr(sys.stdin, termios.TCSANOW, settings)
            App(terminal).run()
    except tui.BackendError as error:
        raise SystemExit(f"Cannot use the interactive terminal. {error}") from error
