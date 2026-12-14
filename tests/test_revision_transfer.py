import json
from pathlib import Path
from random import Random

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.testing import assert_close

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.model.delta_net import DeltaInputsType, GatedDeltaNet, gated_delta_rule
from qwentorch.research.experiment import StudyType, objective, prepare, run
from qwentorch.research.probes import measure, patched_logits
from qwentorch.research.revisions import KEYS, histories
from qwentorch.research.transport import WEIGHTS, TransferType, first_layer, project_first_layer, read_transfer, slow_heads, transfer_losses
from qwentorch.runs import list_checkpoints, load_checkpoint


def test_projection_refactor_preserves_the_original_masked_delta_layer() -> None:
    config = TINY_CONFIG.text_config
    layer = GatedDeltaNet(config)
    tokens = torch.randn(2, 5, config.hidden_size)
    mask = torch.tensor([[False, False, True, True, True], [True] * 5])
    inputs = tokens.masked_fill(~mask.unsqueeze(-1), 0)
    padded = functional.pad(layer.qkv(inputs).transpose(1, 2), (config.linear_conv_kernel_dim - 1, 0))
    query, key, value = layer.activation(layer.convolution(padded)).transpose(1, 2).split(layer.split_sizes, dim=-1)
    elapsed = functional.softplus(layer.time_step(inputs) + layer.time_bias)
    read = gated_delta_rule(
        query.unflatten(-1, layer.key_shape),
        key.unflatten(-1, layer.key_shape),
        value.unflatten(-1, layer.value_shape),
        torch.exp(-layer.log_decay_rate.exp() * elapsed),
        layer.write_gate(inputs).sigmoid(),
    )
    gate = layer.output_gate(inputs).unflatten(-1, layer.value_shape)
    assert_close(layer(tokens, attention_mask=mask), layer.output(layer.norm(read, gate).flatten(-2)))


def test_reverse_scan_matches_the_recurrence_and_its_gradients() -> None:
    rng = torch.Generator().manual_seed(31)
    query = torch.randn(3, 7, 2, 5, generator=rng, requires_grad=True)
    key = torch.randn(3, 7, 2, 5, generator=rng, requires_grad=True)
    value = torch.randn(3, 7, 4, 3, generator=rng, requires_grad=True)
    log_keep = -torch.rand(3, 7, 4, generator=rng, requires_grad=True)
    rate = torch.rand(3, 7, 4, generator=rng, requires_grad=True)
    args = (query, key, value, log_keep, rate)
    paths = read_transfer(DeltaInputsType(*args))
    reconstructed = (paths.coefficients(5).unsqueeze(-1) * value).sum(1)
    actual = gated_delta_rule(query, key, value, log_keep.exp(), rate)[:, -1]
    assert_close(reconstructed, actual)
    assert_close(torch.autograd.grad(reconstructed.sum(), args), torch.autograd.grad(actual.sum(), args))


def test_difference_penalizes_a_surviving_stale_write_but_cancels_shared_errors() -> None:
    old, new, heads = torch.tensor([0]), torch.tensor([1]), torch.tensor([0])
    perfect = torch.eye(2).unsqueeze(-1)
    offset = torch.tensor([0.25, -0.125]).view(1, 2, 1)
    address = torch.tensor([[1.0, 0.0], [1.0, 1.0]]).unsqueeze(-1)

    def losses(directional: Tensor) -> Tensor:
        return transfer_losses(TransferType(address, directional, torch.zeros_like(perfect)), heads, old, new)

    assert_close(losses(perfect), torch.zeros(4))
    assert_close(losses(address), torch.tensor([0.0, 0.0, 0.5, 0.5]))
    shared = losses(perfect + offset)
    assert shared[2] > 0 and shared[3] == 0
    with pytest.raises(ValueError, match="pair"):
        losses(perfect[:1])


def test_auxiliary_gradients_survive_scalar_underflow() -> None:
    q = torch.ones(2, 3, 1, 2)
    rate = torch.full((2, 3, 1), 0.4, requires_grad=True)
    log_keep = torch.full_like(rate, -120, requires_grad=True)
    paths = read_transfer(DeltaInputsType(q, q, q, log_keep, rate))
    assert paths.coefficients(2)[0, 0, 0] == 0
    losses = transfer_losses(paths, torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
    losses.dot(losses.new_tensor(WEIGHTS["edit"])).backward()
    assert log_keep.grad is not None and log_keep.grad[0, 1, 0] < 0
    assert rate.grad is not None and rate.grad[0, 0, 0] != 0


def test_matched_branches_reserved_rivals_and_length_extension() -> None:
    study = StudyType(steps=2, batch_pairs=8, test_batches=2)
    train, short, long = prepare(study, 17)
    assert_close(train[0].tokens, prepare(study, 17)[0][0].tokens)
    for batches, held_out in ((train, False), (short, True), (long, True)):
        for batch in batches:
            assert_close(batch.tokens[::2].sort(1).values, batch.tokens[1::2].sort(1).values)
            assert (batch.answers[::2] != batch.answers[1::2]).all()
            for i, row in enumerate(batch.tokens.tolist()):
                key = row[-1]
                old = batch.old[i // 2].item()
                new = batch.new[i // 2].item()
                assert row[:-2].count(key) == 2 and row[old - 1] == key
                rival = row[new - 1 - i % 2]
                assert (rival == KEYS[KEYS.index(key) ^ 1]) == held_out
                records = list(zip(row[1:-2:3], row[2:-2:3], strict=True))
                assert batch.answers[i] == dict(records)[key]
    for base, extended in zip(short, long, strict=True):
        assert_close(extended.tokens[:, :24], base.tokens[:, :-2])
        assert_close(extended.tokens[::2, 24:], extended.tokens[1::2, 24:])
        assert_close(extended.answers, base.answers)
        assert (extended.tokens.size(1) - 1 - extended.new > base.tokens.size(1)).all()
        decoy = extended.late_decoy()
        assert ((decoy != extended.tokens).sum(1) == 1).all()
        assert_close(decoy[:, -8], decoy[:, -1])
        assert_close(decoy[:, 1:-2:3], extended.tokens[:, 1:-2:3])


def test_padded_baseline_matches_plain_decoder_loss_and_gradients() -> None:
    model = TextDecoder(TINY_CONFIG.text_config)
    pairs = histories(Random(17), 2, held_out=False)
    heads = slow_heads(first_layer(model))
    plain = functional.cross_entropy(model(pairs.tokens).logits[:, -1], pairs.answers)
    padded, _ = objective(model, pairs, heads, "baseline", StudyType())
    assert_close(padded, plain)
    params = tuple(model.parameters())
    assert_close(torch.autograd.grad(padded, params, allow_unused=True), torch.autograd.grad(plain, params, allow_unused=True))


@torch.no_grad()
def test_layer_trace_and_patch_match_the_real_first_layer_and_are_scoped() -> None:
    model = TextDecoder(TINY_CONFIG.text_config).eval()
    pairs = histories(Random(5), 3, held_out=True)
    layer = first_layer(model)
    heads = slow_heads(layer)
    terms = project_first_layer(model, pairs.tokens)
    paths = read_transfer(terms)
    rows = torch.arange(3)
    assert_close(paths.log_survival[::2][rows, pairs.old], paths.log_survival[1::2][rows, pairs.old])
    assert_close(terms.query[::2, -1], terms.query[1::2, -1])
    assert_close(terms.value[::2][rows, pairs.old], terms.value[1::2][rows, pairs.old])
    predicted = (paths.coefficients(layer.key_shape[1]).unsqueeze(-1) * terms.value).sum(1)
    reads = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        reads.append(inputs[0].clone())

    handle = layer.norm.register_forward_hook(capture)
    try:
        delta = torch.ones_like(predicted[:, heads])
        patched_logits(model, pairs.tokens, heads, delta)
        model(pairs.tokens)
    finally:
        handle.remove()
    patched, plain = reads
    assert_close(predicted, plain[:, -1])
    expected = plain.clone()
    expected[:, -1, heads] += delta
    assert_close(patched, expected)


def test_one_update_per_arm_and_saved_measurements(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    study = StudyType(seeds=(17,), steps=1, batch_pairs=2, test_batches=1)
    paths = run(study)
    report = json.loads((paths.results_dir / "run.json").read_text())
    assert report["settings"]["answers_per_arm_seed"] == 4
    results = report["completed"]
    assert {row["arm"] for row in results} == {"baseline", "address", "absolute", "edit"}
    assert len({row["parameters_with_grad"] for row in results}) == 1
    assert all(row["steps"] == row["curve"][0]["step"] == 1 for row in results)
    assert "Edit minus absolute" in (paths.results_dir / "summary.md").read_text()
    assert not list_checkpoints()
    saved = torch.load(paths.results_dir / "17-inputs.pt", weights_only=True)
    batch = prepare(study, 17)[2][0]
    assert_close(saved["long"][0]["tokens"], batch.tokens)
    edit = next(row for row in results if row["arm"] == "edit")
    model = load_checkpoint(paths.model_dir / "17-edit.pt")
    metrics = measure(model, batch, torch.tensor(edit["heads"]))
    assert_close(metrics, torch.load(paths.results_dir / "17-edit-long.pt", weights_only=True))
    assert edit["long"]["joint"] == metrics["joint"].mean().item()
