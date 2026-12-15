## One project, five coding agents

I asked five coding agents to build an educational PyTorch version of Qwen4-35B-A3B from the same brief. I wanted to review each build in phases, train a smaller model and talk to it. Mostly, I wanted to see whose code I’d enjoy maintaining.

Each implementation went through 3,600 pretraining updates, 800 fine-tuning updates and the same question. The [run records and graphs](eval/bench/) explain where the setups differed. The [comparison](eval/comparison.md) covers the code, the workflow and the replies.

Then I gave each agent [one open research prompt](eval/novel_prompt.md). What would it bet on if it could pick the problem? The [research review](eval/novel_research_eval.md) looks at the ideas and how to test them. Experimental results are still pending.

| Original implementation on `main` | Experiment on `novel_research_eval` |
|---|---|
| [Astra 6.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62) | [Transfer a correction between memories](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra62/tree/novel_research_eval) |
| [Astra 6.3](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63) | [Teach a decoder when to forget](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63/tree/novel_research_eval) |
| [Carbon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon) | [Reduce interference between writes](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-carbon/tree/novel_research_eval) |
| [Fable 5.2](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52) | [Feed prediction errors to later layers](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-fable52/tree/novel_research_eval) |
| [Neon](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon) | [Update a separate memory from prediction errors](https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-neon/tree/novel_research_eval) |

---

# Qwen4-35B-A3B in PyTorch

Explore the Qwen4-35B-A3B architecture by training a tiny text decoder on a short story. Then fine-tune it on questions about the story and compare its answers.

This version was built with **Astra 6.3 in the Codex CLI**. It's one of several implementations of the same project used to compare design choices and code style across models and coding agents.

## Quickstart

You'll need [uv](https://docs.astral.sh/uv/) and Python 3.14. The default run trains from scratch on CPU using the [bundled story](qwentorch/example.txt).

```sh
git clone https://github.com/ArdeaAI/qwen4-35BA3B-to-torch-astra63.git
cd qwen4-35BA3B-to-torch-astra63
uv sync --locked
uv run train
uv run prompt "At dawn the red train" --max-new-tokens 20
```

`train` saves a checkpoint after each of eight epochs. `prompt` prints the input and its continuation. One example from the default run is `At dawn the red train leaves the station.`

For the **terminal interface**, run `uv run app`. Use ↑ and ↓ to move, Enter or Space to select, Backspace to go back, and `q` to quit. Ctrl-C interrupts training.

## Fine-tune and compare

```sh
uv run posttrain
uv run prompt "Which train runs at dawn?" --max-new-tokens 10
uv run prompt "What color is the dawn train?" --max-new-tokens 10
```

`posttrain` starts a separate run with 16 passes over [three instruction and response pairs](qwentorch/instructions.jsonl). In one default CPU run, the model answered **red** to the first question, which it had seen during fine-tuning, and **blue** to the rephrased question. The [story](qwentorch/example.txt) gives the same answer to both.

`prompt` and `posttrain` use the newest run's latest checkpoint unless you pass `--checkpoint PATH`. To see predictions before and after fine-tuning, add `--compare PATH` to either prompt command above. Use the **Base checkpoint** path printed by `posttrain`.

## Use your own data

The first run of each training command copies its bundled example into `datasets/` if you omit `--dataset`. You can edit those copies or supply your own files.

| Command | Input |
| --- | --- |
| `uv run train --dataset datasets/stories --epochs 3` | A UTF-8 file or a directory of `.txt` files |
| `uv run posttrain --dataset datasets/pairs.jsonl` | One JSON object per line with `instruction` and `response` strings |

```json
{"instruction":"Which train runs at dawn?","response":" red"}
```

The [loader](qwentorch/data.py) preserves the leading space in `" red"`. The instruction supplies context. Only the response and end token contribute to the loss. Each pair can contain up to 511 UTF-8 bytes, leaving one of 512 input positions for the start token.

Both training commands accept `--device mps` or `--device cuda` on supported hardware. Use `--help` for all options.

## Inspect a run

Checkpoints and results share a `YYYYMMDD_HHMMSS-slug` run name. Git ignores `model/`, `results/`, and `datasets/`.

| File | Contents |
| --- | --- |
| `model/<run>/epoch-0001.pt` | Decoder weights and configuration, one file per epoch |
| `results/<run>/run.json` | Settings, step counts, scored tokens, loss, and accuracy |
| `results/<run>/training.png` | Next-token loss and accuracy, starting with the epoch-zero baseline |

## Architecture

[Both configurations](qwentorch/model/config.py) use three Gated DeltaNet layers followed by one sparse attention layer. `FULL_CONFIG` repeats this block ten times using [Qwen's published dimensions](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json). The CLI uses `TINY_CONFIG`, with one block and a hidden width of 64.

Start with the [text decoder](qwentorch/model/decoder.py) to trace [expert routing](qwentorch/model/experts.py) and [multi-token prediction](qwentorch/model/mtp.py). The [vision encoder](qwentorch/model/vision.py) and [multimodal model](qwentorch/model/multimodal.py) are available through Python. The training commands work with text only.

## Development

Run `uv run poe devops` for Ruff linting, ty type checking, and [pytest](tests/). Run `uv run poe format` to format the code.

## Original README.md and prompts used for each model/harness

```
### qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.
```

### Original Prompt

```
Take a look at the ./README.md and come up with a starting plan. You should do this in logical phases where I review the code and make a commit or tell you to correct at the end of each phase before telling you to continue. You should start simply with the repo structure and where you plan to put everthing.
```

### Follow-up after phases

```
Overwrite the README.md with a proper one that follows typical OSS GitHub repo standards with a good, but concise usage guide inline. I did this same repo across several models/agents to compare the choices and code style of each. This one was Astra 6.3 in the codex cli.
```
then
```
Make the total number of optimizer updates configurable for every training stage this repository already implements. I need to enter an arbitrary positive integer in the TUI and specify it through the CLI for pretraining, supervised post-training, and DPO wherever those stages exist.

One step means one completed optimizer update. If I request 37 steps, a successful run must perform exactly 37 updates, including when a dataset traversal ends before step 37 or the limit falls partway through an epoch. Preserve the existing defaults and CLI flags when I omit the override. Follow this repo's naming and UI conventions. Show the selected total before starting, validate the value, and make progress and the final checkpoint reflect the completed count.

Inspect each stage first. If both interfaces already satisfy this, verify them and leave the implementation alone. Limit edits to the step controls and their focused tests. Preserve model presets, architecture, objectives, tokenization, and data loading.

Verify an off-menu count, invalid input, and default behavior. Report the exact command, TUI keys, test results, and any failure for every supported stage. Leave changes uncommitted and unstaged.
```

## License

[MIT License with Attribution](LICENSE) © 2026 Ardea AI Corp.

> This software is based on work originally developed by Ardea AI Corp.
