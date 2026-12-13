from dataclasses import replace

import pytest
import torch
from torch.nn import functional
from torch.testing import assert_close

from qwentorch.model.attention import QwenSparseAttention
from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.model.delta_net import GatedDeltaNet


def test_next_token_and_mtp_losses_reach_the_decoder() -> None:
    config = TINY_CONFIG.text_config
    model = TextDecoder(config)
    tokens = torch.tensor([[256, 10, 20, 30, 40, 50], [256, 11, 22, 33, 44, 55]])
    output = model(tokens, mtp_steps=1)
    (auxiliary,) = output.mtp_logits
    assert output.logits.shape == (2, 6, config.vocab_size)
    assert auxiliary.shape == (2, 5, config.vocab_size)

    next_loss = functional.cross_entropy(output.logits[:, :-1].transpose(1, 2), tokens[:, 1:])
    mtp_loss = functional.cross_entropy(auxiliary[:, :-1].transpose(1, 2), tokens[:, 2:])
    (next_loss + mtp_loss).backward()
    for name, parameter in model.named_parameters():
        if ".indexer." in name:
            # Block selection returns integer positions.
            assert parameter.grad is None
        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert torch.count_nonzero(parameter.grad) > 0, name


@torch.no_grad()
def test_each_mtp_step_consumes_exactly_one_more_token() -> None:
    model = TextDecoder(TINY_CONFIG.text_config)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
    plain = model(tokens)
    output = model(tokens, mtp_steps=2)
    assert plain.mtp_logits == ()
    assert_close(plain.logits, output.logits)
    assert [logits.size(1) for logits in output.mtp_logits] == [6, 5]

    # Changing token 5 first affects the main prediction at 5, then auxiliary predictions at 4 and 3.
    tokens[0, 4] = 99
    changed = model(tokens, mtp_steps=2)
    before = (output.logits, *output.mtp_logits)
    after = (changed.logits, *changed.mtp_logits)
    for step, (original, modified) in enumerate(zip(before, after, strict=True)):
        first_change = 4 - step
        assert_close(original[:, :first_change], modified[:, :first_change])
        assert not torch.allclose(original[:, first_change], modified[:, first_change])


@torch.no_grad()
def test_mtp_normalizes_the_four_streams_together_before_adding_the_token() -> None:
    config = TINY_CONFIG.text_config
    model = TextDecoder(config)
    mtp = model.mtp
    assert mtp is not None
    for parameter in mtp.parameters():
        parameter.zero_()
    torch.nn.init.eye_(mtp.fc_hidden.weight)
    torch.nn.init.eye_(mtp.fc_embedding.weight)

    # The four streams contain 1, 2, 3 and 4, so their joint mean square is 7.5.
    streams = torch.tensor([1.0, 2.0, 3.0, 4.0]).repeat_interleave(config.hidden_size).view(1, 1, -1)
    token = torch.full((1, 1, config.hidden_size), 2.0)
    positions = model.rotary(torch.tensor([[1]]))
    combined, _ = mtp(streams, token, positions)
    expected = streams / (7.5 + config.rms_norm_eps) ** 0.5 + 2 / (4 + config.rms_norm_eps) ** 0.5
    assert_close(combined, expected)
    with pytest.raises(ValueError, match="embedding"):
        mtp(streams.expand(1, 2, -1), token, model.rotary(torch.tensor([[1, 2]])))


@torch.no_grad()
def test_padding_does_not_affect_valid_predictions() -> None:
    model = TextDecoder(TINY_CONFIG.text_config)
    tokens = torch.tensor([[8, 9, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0]])
    padded = model(tokens, attention_mask=mask, mtp_steps=2)
    unpadded = model(tokens[:1, 2:], mtp_steps=2)
    for batch, single in zip((padded.logits, *padded.mtp_logits), (unpadded.logits, *unpadded.mtp_logits), strict=True):
        assert torch.isfinite(batch).all()
        assert_close(batch[:1, 2:], single)


def test_decoder_checks_inputs_before_running_layers() -> None:
    config = replace(TINY_CONFIG.text_config, max_position_embeddings=2)
    model = TextDecoder(config)
    single = torch.tensor([[1]], dtype=torch.int32)
    assert model(single).logits.shape == (1, 1, config.vocab_size)
    for invalid in (single.float(), single[0], single[:, :0], single.expand(1, 3)):
        with pytest.raises(ValueError, match="token"):
            model(invalid)
    with pytest.raises(ValueError, match="mask"):
        model(single, attention_mask=torch.ones(1, 2))
    for steps in (-1, 1):
        with pytest.raises(ValueError, match="mtp_steps"):
            model(single, mtp_steps=steps)
    without_mtp = TextDecoder(replace(config, mtp_layer_types=()))
    with pytest.raises(ValueError, match="mtp_steps"):
        without_mtp(torch.tensor([[1, 2]]), mtp_steps=1)


def test_dedicated_mtp_embeddings_only_see_the_shifted_tokens() -> None:
    config = replace(TINY_CONFIG.text_config, tie_word_embeddings=True, mtp_use_dedicated_embeddings=True)
    model = TextDecoder(config)
    assert model.lm_head.weight is model.embed_tokens.weight
    assert model.mtp_embedding is not None
    output = model(torch.tensor([[1, 2, 3]]), mtp_steps=1)
    output.mtp_logits[0].square().sum().backward()
    gradient = model.mtp_embedding.weight.grad
    assert gradient is not None
    assert_close(gradient.ne(0).any(dim=1).nonzero().flatten(), torch.tensor([2, 3]))
    attention = model.layers[0].attention
    assert isinstance(attention, GatedDeltaNet)
    assert attention.output.weight.grad is not None


def test_full_decoder_topology_without_allocating_weights() -> None:
    with torch.device("meta"):
        model = TextDecoder(FULL_CONFIG.text_config)
        pattern = [GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, QwenSparseAttention]
        assert [type(layer.attention) for layer in model.layers] == pattern * 10
        assert [number for number, layer in enumerate(model.layers, 1) if layer.ple is not None] == [2]
        assert model.embed_tokens.weight is not model.lm_head.weight
        assert model.mtp_embedding is None
        assert model.mtp is not None and len(model.mtp.layers) == 1
        assert isinstance(model.mtp.layers[0].attention, QwenSparseAttention)
        assert model.mtp.layers[0].ple is None
        assert model.mtp.hidden_norm.weight.shape == (8192,)
        assert model.mtp.fc_hidden.weight.shape == model.mtp.fc_embedding.weight.shape == (2048, 2048)
        output = model(torch.empty(1, 5, dtype=torch.long), mtp_steps=1)
        assert output.logits.shape == (1, 5, 248_320)
        assert output.mtp_logits[0].shape == (1, 4, 248_320)
