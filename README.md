# qwen4-35BA3B-to-torch-astra63
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./model/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.

## Project map

### Trying a training run in the terminal

Run `uv run app` or `uv run poe app` in an interactive terminal. The [app](qwentorch/tui.py#L27) renders inline with [PyTatui](https://pypi.org/project/pytatui/), the Python bindings for Ratatui. It leaves mouse selection and scrolling to the terminal.

1. Choose **Pretrain**. Keep the example story or edit **Dataset** to point to a UTF-8 file or a directory of `.txt` files. Choose **Start training** to run the selected number of epochs on the CPU.
2. Compare loss and accuracy against epoch zero. Press Backspace to return to the main menu.
3. Choose **Prompt a snapshot** and select an epoch. Type `At dawn the red train` and press Enter. Press Backspace to try the same prompt with another epoch, or Enter to edit it.
4. Choose **Fine-tune a snapshot**, select a starting epoch, and choose **Start training**. Try `Which train runs at dawn?` with both the original and fine-tuned snapshots.

Use ↑ and ↓ to move or scroll, Enter or Space to select, Backspace to go back, and `q` to quit.
While editing, ← and → move the cursor, Backspace deletes, Esc cancels, and spaces and `q` are ordinary text.
Ctrl-C interrupts the app, including during training. Snapshots from completed epochs stay on disk.

### Walking through the model

Start in [`qwentorch/model/`](qwentorch/model/). The model operates on tensors. Dataset loading, checkpoint files, and terminal interaction stay outside this directory.

| Module | What to look for |
| --- | --- |
| [`config.py`](qwentorch/model/config.py) | Full Qwen4 dimensions and a tiny configuration for local experiments with the same building blocks |
| [`embeddings.py`](qwentorch/model/embeddings.py) | How token IDs and short token sequences become vectors |
| [`layers.py`](qwentorch/model/layers.py) | Normalization, activations, positional rotations, and gated residuals |
| [`delta_net.py`](qwentorch/model/delta_net.py) and [`attention.py`](qwentorch/model/attention.py) | How Gated DeltaNet and Qwen Sparse Attention use earlier tokens |
| [`experts.py`](qwentorch/model/experts.py) | How the router selects experts and combines their outputs with the shared expert |
| [`decoder.py`](qwentorch/model/decoder.py) and [`mtp.py`](qwentorch/model/mtp.py) | How decoder layers produce next-token scores and how multi-token prediction extends them |
| [`vision.py`](qwentorch/model/vision.py) and [`multimodal.py`](qwentorch/model/multimodal.py) | How visual inputs become embeddings and enter the decoder alongside text |

### Comparing the configurations

[`FULL_CONFIG`](qwentorch/model/config.py) follows [Qwen's published dimensions](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json).
Its 40 decoder layers repeat a four-layer pattern ten times. Three Gated DeltaNet layers lead into one Qwen Sparse Attention layer.
The checkpoint calls that fourth layer `full_attention`. We follow the [Transformers implementation](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L197-L201) and call it `indexed_attention` because an indexer selects which blocks to attend to.

`TINY_CONFIG` keeps one repetition, reduces the hidden width from 2,048 to 64, and allows up to 512 tokens.
You can inspect either configuration without allocating weights.

```python
from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG

for config in (FULL_CONFIG, TINY_CONFIG):
    text = config.text_config
    print(text.num_hidden_layers, text.hidden_size, text.layer_types[:4])
```

### Following a token through the model

In the tiny model, each token ID selects a 64-number vector. The decoder starts with four copies of that vector, one per residual stream.
[`GatedResidual`](qwentorch/model/layers.py) mixes the streams into a single input for a block. After the block runs, `inject_residual` adds its output back to each stream with a separate learned gate.

Layer 2 also uses [`PerLayerEmbedding`](qwentorch/model/embeddings.py). For the sequence `A B C`, the token at `C` looks up features for both `B C` and `A B C`.
The [n-gram hash](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L746-L904) stops looking back at an end-of-sequence token.
Each stream gates the resulting features before a causal convolution adds local context.

### How Gated DeltaNet remembers earlier tokens

In [`GatedDeltaNet`](qwentorch/model/delta_net.py), each value head keeps a matrix that maps keys to predicted values. The tiny model has eight of these matrices per layer, each 16 by 16.
At each token, the layer retains a learned fraction of the previous state. It uses the current key to predict a value, writes a fraction of the prediction error back into the matrix, then reads the updated state with the query.

The [three-token test](tests/test_delta_net.py#L12) walks through the [recurrent rule](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L384-L448) with simple numbers.
At the second token, the retained state predicts 1 and the target is 6. With a write rate of 0.5, the prediction becomes `1 + 0.5 × (6 - 1) = 3.5`.

### How Qwen Sparse Attention selects tokens

The [indexer](qwentorch/model/attention.py) groups valid tokens into blocks of four. It averages each block's keys, normalizes the result, and applies the rotary position of the block's first token.
Each query ranks the completed blocks. Attention reads individual keys and values from the selected blocks plus the visible part of the unfinished block.

In the [tiny example](tests/test_attention.py#L32), token 35 can see eight complete blocks and three more tokens. At token 36 the ninth block is complete, so the indexer picks eight of the nine blocks and attention reads 32 tokens.
Ties favor earlier blocks. The [reference selection rule](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1180-L1243) returns integer positions, so the attention loss alone cannot train the indexer's ranking weights.

### How a token reaches its experts

The [router](qwentorch/model/experts.py) picks eight of 256 experts per token in the full model and two of eight in the tiny model.
In the [three-expert test](tests/test_experts.py#L12), the router gives one token probabilities of 60%, 30%, and 10%. Keeping the top two leaves 90% of the original probability, so their weights become `60/90 = 2/3` and `30/90 = 1/3`.

The layer groups tokens by their selected experts, runs each group through its expert's SwiGLU projections, and adds the weighted results back in token order.
Every token also passes through a [shared expert](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L724-L743). A separate sigmoid gate decides how much of that output to add.

### Predicting the next token and the one after it

In [`TextDecoder`](qwentorch/model/decoder.py), each [decoder layer](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1521-L1571) updates the four streams twice, once through attention and once through the experts.
The final mixer reads one vector from those streams. The vocabulary head turns it into one score per possible next token.

For the sequence `A B C D`, the main prediction at `A` targets `B`. With `mtp_steps=1`, [multi-token prediction](qwentorch/model/mtp.py) takes the streams at `A` and the actual embedding of `B` to predict `C`.
It [normalizes the four streams together](https://github.com/sgl-project/sglang/blob/1b5b534b96e781445383baf7dbeebfb4e1bcefa9/python/sglang/srt/models/qwen4_exp_mtp.py#L110-L120), projects each one, and adds the projected token embedding to all four.
The result passes through a separate sparse attention layer and its experts, then a separate mixer and the same vocabulary head.

```python
import torch

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder

model = TextDecoder(TINY_CONFIG.text_config)
tokens = torch.tensor([[65, 66, 67, 68]])
output = model(tokens, mtp_steps=1)
print(output.logits.shape)  # [1, 4, 261]
print(output.mtp_logits[0].shape)  # [1, 3, 261]
```

Each additional step reuses the auxiliary layer and consumes one more known token. By default, `mtp_steps=0` runs only the main decoder.
The [loss example](tests/test_decoder.py#L14) drops the last prediction from each output because its target falls beyond the input sequence.

### Following an image into the decoder

The tiny [vision encoder](qwentorch/model/vision.py) divides a 16 by 24 image into four rows of six patches, each 4 by 4 pixels.
It duplicates the image to fill the two frames that the 3D convolution reads together.
Each patch can attend to all 24 patches. The [merger](https://github.com/huggingface/transformers/blob/228fb4590c2bb124b01671631881fe1e2b120884/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1793-L1806) then combines each 2 by 2 square into one vector, leaving two rows of three vectors.

[`Qwen4Model`](qwentorch/model/multimodal.py) replaces six image placeholders with those vectors. The decoder still uses the original IDs for its n-grams.
The [position test](tests/test_multimodal.py#L15) shows how time, row, and column coordinates let the next text token resume just beyond the grid.

```python
import torch

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.multimodal import Qwen4Model

config = TINY_CONFIG
model = Qwen4Model(config)
image = torch.randn(3, 16, 24)
placeholders = [config.image_token_id] * 6
tokens = torch.tensor([[config.vision_start_token_id, *placeholders, config.vision_end_token_id, 65]])
output = model(tokens, media=[image])
print(output.logits.shape)  # [1, 9, 261]
```

Pass prepared floating-point tensors in the order they appear across the batch. Images use `[channels, height, width]` and videos use `[frames, channels, height, width]`.
Both spatial dimensions must be multiples of 8 for the tiny model or 32 for the full model.
For a video, give each pair of frames its own [group of video placeholders](tests/test_multimodal.py#L49), separated by text or vision boundary tokens.
The encoder repeats the last frame if the frame count is odd.

### Turning text into next-token targets

[`TextDataset`](qwentorch/data.py) copies the [example story](qwentorch/example.txt) to `datasets/example.txt` on first use. You can edit that copy or pass a path to a UTF-8 file or a directory of `.txt` files.
Each file is a separate document. The loader keeps the tokenized documents in memory and reads files in name order. A seed shuffles the windows reproducibly for one pass through the dataset.

```python
from qwentorch.data import ByteTokenizer, TextDataset

dataset = TextDataset(sequence_length=32)
batch = next(dataset.batches(batch_size=2, seed=7))
print(batch.input_ids.shape)  # [2, 32]
print(ByteTokenizer().encode("Aé"))  # [65, 195, 169]
```

The tiny model uses one token per UTF-8 byte. ID 256 marks both ends of a document.
The [window test](tests/test_data.py#L34) uses the file `ABCD` with a sequence length of three.

| Window | Input IDs | Next-token targets | Attention mask |
| --- | --- | --- | --- |
| First | `256, 65, 66` | `65, 66, 67` | `1, 1, 1` |
| Second | `67, 68, 256` | `68, 256, -100` | `1, 1, 0` |

The first window predicts `C` (67). The next one starts with `C` to predict `D`. The final input slot is padding, so its mask is zero and PyTorch cross entropy ignores its target of -100.
The main logits align directly with `batch.targets`. The first auxiliary prediction aligns with `batch.targets[:, 1:]`.

For the full model, save [Qwen's pinned vocabulary](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tiktoken.model) locally and pass `tokenizer=Qwen4Tokenizer(Path("datasets/tiktoken.model"))` to `TextDataset`.
The tokenizer verifies the file's SHA-256 digest and treats special-token spellings in the source as ordinary text.

### Pretraining the tiny text decoder

From the repository root, run `uv run train` or `uv run poe train`. The default run starts from random weights and trains on `datasets/example.txt` for eight epochs on the CPU.
An epoch is one pass through the story. The decoder sees up to four windows of 32 tokens at each optimizer step.

```sh
uv run train --dataset datasets/example.txt --name first-story --epochs 3
uv run train --help
```

Use `--dataset` with your own file or directory. The seed controls initialization and the order of windows in each epoch.
Use `--device mps` on an Apple GPU or `--device cuda` on a CUDA device.

In [the training loop](qwentorch/train.py#L93), AdamW updates the weights using the sum of two [cross-entropy losses](qwentorch/train.py#L48).
One scores the next token. The other scores the token after it, given the actual next token. A batch with no second target skips that loss.
The discrete sparse indexer gets no gradient from these losses. The vision encoder stays outside this text-only run.

Epoch zero shows how well the untrained model predicts the next token. After each epoch, [the scorer](qwentorch/train.py#L63) reads the same training text with the updated weights.
It counts every real target once and ignores padding. Lower loss and higher accuracy show how well the model fits this corpus. Evaluating generalization would require separate text.

### Inspecting a run

[`create_run`](qwentorch/runs.py#L41) pairs two directories under a name such as `20261213_124735-first-story`. The slug defaults to the dataset name. A numeric suffix keeps runs separate if a name is already taken.

| File | Contents |
| --- | --- |
| `model/<run>/epoch-0001.pt` | Decoder weights, configuration, tokenizer identity and epoch number. Each completed epoch gets its own snapshot. |
| `results/<run>/run.json` | Run settings and per-epoch step count, scored token count, next-token loss and accuracy |
| `results/<run>/training.png` | [Matplotlib graphs](qwentorch/plotting.py#L13) of loss and accuracy from epoch zero through the final epoch |

Pass a snapshot path to [`load_checkpoint`](qwentorch/runs.py#L104) to restore the decoder in evaluation mode on the CPU. The snapshots omit optimizer state, so each `uv run train` starts a fresh experiment.

### Continuing a prompt

After training, try the opening of the example story.

```sh
uv run prompt "At dawn the red train" --max-new-tokens 20
uv run prompt "At dawn the red train" --temperature 0.7 --top-k 5 --seed 7
```

The [prompt command](qwentorch/main.py#L72) prints the prompt and continuation to standard output and the checkpoint path to standard error.
It selects the [highest numbered epoch in the newest run with a snapshot](qwentorch/runs.py#L125). To compare epochs, pass `--checkpoint` with the path to a specific `.pt` file.

[`generate`](qwentorch/generate.py#L54) reads the scores at the last position, appends one byte, and runs the decoder again with the most recent 512 tokens.
It stops at the text boundary or after 64 new bytes by default. Vision tokens are excluded. Invalid or incomplete UTF-8 bytes appear as escapes such as `\xc3`.

At temperature zero, the decoder picks the highest score. A positive temperature enables sampling.
The second command samples from the five highest scores with a fixed seed so you can repeat the experiment.

### Fine-tuning a snapshot on instructions

After pretraining, run `uv run posttrain` or `uv run poe posttrain`. Both start from the latest snapshot, which can itself be fine-tuned.
For a repeatable comparison, set `base` to the snapshot you want to start from. Replace the example path with yours.

```sh
base=model/20261213_124735-example/epoch-0008.pt
uv run posttrain --checkpoint "$base"
uv run prompt "Which train runs at dawn?" --compare "$base" --max-new-tokens 10
```

`--compare` shows the base and selected predictions with the same prompt, token limit and sampling settings. The selected snapshot defaults to the latest epoch. Pass `--checkpoint` to select a different one.
Now try `What color is the dawn train?` with the same snapshots. The story gives the same answer, but the model has never trained on that wording in the bundled examples.

[Fine-tuning](qwentorch/posttrain.py#L16) starts a fresh AdamW optimizer and saves a separate run. Epoch zero scores the starting weights. The default run makes 16 passes over [three examples](qwentorch/instructions.jsonl) copied to `datasets/instructions.jsonl` on first use.
The run's `run.json` records the starting checkpoint. Its scores and `training.png` measure how well the model fits those responses.

For your own examples, pass `--dataset path/to/pairs.jsonl`. Write one UTF-8 JSON object per line.

```json
{"instruction":"Which train runs at dawn?","response":" red"}
```

[`InstructionDataset`](qwentorch/data.py#L151) joins the two strings exactly as written. The leading space in `" red"` is the first byte the model learns to predict.
The start token and both strings must fit in `--sequence-length` (512 tokens by default). An oversized pair raises an error with its line number.

The [batching code](qwentorch/data.py#L95) keeps the instruction visible to attention and sets its targets to `-100`. Both losses ignore those targets.
For this pair, the scorer counts the four bytes of `" red"` and the end token, for five targets in all. The [masking test](tests/test_posttrain.py#L17) walks through the alignment with a multibyte character and padding.

The root `datasets/`, `model/`, and `results/` directories are local and ignored by Git. Run `uv run poe devops` to lint, type-check, and run the [tests](tests/).
