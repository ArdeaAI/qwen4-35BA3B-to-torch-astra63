# Can a decoder learn what a correction should erase?

A hybrid model can answer a correction by looking up the latest fact through sparse attention. Did its recurrent memory actually discard the stale fact? My bet is that **training the change in each write’s influence** makes revisions survive longer stretches of interference. If it works, revision logs could teach selective forgetting without adding parameters or inference state.

## Run from the repo root

```sh
uv run --locked python -m qwentorch.research.experiment
```

The [runner](qwentorch/research/experiment.py#L169) generates all inputs and trains the tiny hybrid decoder on CPU with four threads. Open the printed `results/<run>/summary.md`. Alongside it, `run.json` records settings, parameter counts, timings, curves and scores. The `.pt` files store batches and per-pair measurements. Final weights in `model/<run>/` stay out of default checkpoint selection.

## What changes in a pair?

Each [record](qwentorch/research/revisions.py#L39) contains a decoy key, an owner key and a value. Only the owner receives the assignment. Spaces below separate records.

| History fragment | Next byte |
| --- | --- |
| `CA2 … AB7 … ?A` | `2` |
| `CA2 … BA7 … ?A` | `7` |

The swap preserves the old write, all payload bytes and the final query window. Layer one computes scalar retention from each token alone. Its product after the old write is identical across branches up to roundoff. **Only intervening directional erases can change the old write’s coefficient at that read.** The rest of the decoder can still solve the task by other means.

## Code walkthrough

1. [Expose DeltaNet’s projections](qwentorch/model/delta_net.py#L101) and [scan backwards](qwentorch/research/transport.py#L29) from the normalized final query `p = q`. At each position record `bᵢ = βᵢ kᵢᵀ p`, then update `p ← p − bᵢ kᵢ`. With normalized keys, write rates β and retention α, the pre-norm read is the sum of `cᵢ vᵢ` where `cᵢ = bᵢ exp(Σⱼ>ᵢ log αⱼ) / √d`. This costs linear work in length for one query. We can train b even when scalar survival underflows.
2. [Supervise four heads](qwentorch/research/transport.py#L92), the slower one at initialization in each key group. Let `u = b_keep − one_hot(old)` and `w = b_revise − one_hot(new)`. Independent error is `A = (‖u‖² + ‖w‖²)/2`. Paired error is `D = ‖u − w‖²/2`. Shared errors cancel in D. Holding the gates, keys and query fixed, D equals half the expected squared error in the change of the decay-free read under identical random payloads in both histories, independent across positions with zero mean and unit variance.
3. [Restore the stale write](qwentorch/research/probes.py#L34) on revised inputs by adding `(c_keep,old − c_revise,old) v_old` before first-layer normalization at the query. The sham cyclically shifts the added features, preserving each head’s perturbation norm. Compare joint accuracy and the new-minus-old logit margin.

| Arm | Auxiliary objective |
| --- | --- |
| baseline | Zero |
| address | Fit `βᵢ kᵢᵀ q` to all matching write positions, including stale ones |
| absolute | A, using the same source labels and erase trace independently |
| edit | (A + D)/2, emphasizing errors that change across the pair |

[All arms](qwentorch/research/experiment.py#L59) train on final-byte cross-entropy over 261 logits without MTP. Each auxiliary arm also minimizes `log(1 + 10 × cumulative negative log retention)` after the old write. The combined auxiliary weight is 0.5. Every arm backpropagates the same graph, with zero auxiliary weights for baseline. This matches nominal work and overstates ordinary baseline cost. Standard training is unchanged.

## Prediction and decision rule

**No runs yet.** Within each seed (17, 41, 83), arms share initial weights and batches. Each gets 600 AdamW updates of 16 pairs, 499,200 input tokens and 19,200 answers. Score final weights on 512 held-out pairs per seed. Reserve A/B, C/D, E/F and G/H as rivals at the second mention for evaluation. All symbols occur in training.

Extend the same 26-byte test pairs to 62 bytes with 12 unrelated assignments, crossing the 32-token sparse budget. A separate stress test puts the queried key in a later decoy slot, preserving both answers.

**Primary metric** is edit minus absolute in long joint accuracy. A pair scores one only if both answers are correct.

- **Pursue** if the mean gain reaches 5 percentage points, all three differences are positive and edit beats both other controls on average. I predict stale magnitude below half the live magnitude in each edit run. Restoring the old write should reduce the margin more than sham and shrink the accuracy advantage.
- **Weaken** the claim if the late decoy removes the gain. If absolute ties edit and both beat address, direct source supervision may suffice.
- **Reject** the paired training bet here if absolute consistently wins. Reject selective erasure as the explanation for a gain if the old coefficient stays unchanged or restoration has no effect beyond sham. A shared floor or ceiling is inconclusive.

Three seeds only screen for a large effect. The intervention can change downstream routing. Repeated revisions, noisy source labels and natural text remain open.

## Closest work

[Yang et al.](https://arxiv.org/abs/2412.06464) supply the update. [Lee et al., §2.2](https://arxiv.org/pdf/2609.33093) already decompose recurrent writes and intervene on pretrained memory. [Hu et al.](https://arxiv.org/abs/2612.13272) study revision interference and alternative write interfaces. [Teney et al.](https://arxiv.org/abs/2004.09034) supervise decision gradients with counterfactual pairs. [Choi et al.](https://aclanthology.org/2020.emnlp-main.543/) apply counterfactual supervision to text classification attention. [Lindqvist and Orvieto](https://arxiv.org/abs/2611.32969) improve recall through repetition and loss weighting.

I found no prior use of **paired supervision of the signed change in directional DeltaNet write coefficients under a swap that holds scalar forgetting fixed**. That combination is my novelty claim. An equivalent objective may exist under other terminology.

## Separate tests

```sh
uv run --locked pytest -q tests/test_revision_transfer.py tests/test_delta_net.py tests/test_decoder.py
```

The [new tests](tests/test_revision_transfer.py) include a one-update comparison in a temporary directory. They are unrun.
