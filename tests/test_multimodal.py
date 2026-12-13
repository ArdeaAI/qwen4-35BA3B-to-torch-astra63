import pytest
import torch
from torch.testing import assert_close

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.multimodal import Qwen4Model

START = TINY_CONFIG.vision_start_token_id
END = TINY_CONFIG.vision_end_token_id
IMAGE = TINY_CONFIG.image_token_id
VIDEO = TINY_CONFIG.video_token_id


@torch.no_grad()
def test_image_replaces_only_placeholders_and_text_resumes_after_the_largest_axis() -> None:
    model = Qwen4Model(TINY_CONFIG)
    image = torch.randn(3, 16, 24)
    tokens = torch.tensor([[0, START, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, END, 65]])
    mask = tokens.ne(0)
    embeddings, positions = model.prepare_inputs(tokens, [image], attention_mask=mask)
    assert_close(embeddings[0, 2:8], model.vision(image).reshape(6, 64))
    assert_close(embeddings[:, [1, 8, 9]], model.decoder.embed_tokens(tokens[:, [1, 8, 9]]))
    expected = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1, 4, 5],
            [0, 0, 1, 1, 1, 2, 2, 2, 4, 5],
            [0, 0, 1, 2, 3, 1, 2, 3, 4, 5],
        ]
    )
    assert_close(positions[:, 0], expected)
    output = model(tokens, media=[image], attention_mask=mask)
    expected_output = model.decoder(tokens, inputs_embeds=embeddings, position_ids=positions, attention_mask=mask)
    assert_close(output.logits, expected_output.logits)
    flat = model.decoder(tokens, inputs_embeds=embeddings, attention_mask=mask)
    assert not torch.allclose(output.logits[:, -1], flat.logits[:, -1])


@torch.no_grad()
def test_masked_slots_do_not_split_a_visual_grid() -> None:
    model = Qwen4Model(TINY_CONFIG)
    image = torch.randn(3, 8, 16)
    tokens = torch.tensor([[START, IMAGE, 0, IMAGE, END]])
    embeddings, positions = model.prepare_inputs(tokens, [image], attention_mask=tokens.ne(0))
    assert_close(embeddings[0, [1, 3]], model.vision(image).reshape(2, 64))
    assert_close(positions[2, 0], torch.tensor([0, 1, 0, 2, 3]))


@torch.no_grad()
def test_video_groups_are_separated_by_text_and_media_follow_batch_order() -> None:
    model = Qwen4Model(TINY_CONFIG)
    video = torch.randn(4, 3, 8, 16)
    image = torch.randn(3, 8, 8)
    tokens = torch.tensor(
        [
            [START, VIDEO, VIDEO, END, 42, START, VIDEO, VIDEO, END],
            [START, IMAGE, END, 1, 2, 3, 4, 5, 6],
        ]
    )
    embeddings, positions = model.prepare_inputs(tokens, [video, image])
    assert_close(embeddings[0, [1, 2, 6, 7]], model.vision(video).reshape(4, 64))
    assert_close(embeddings[1, 1], model.vision(image).reshape(64))
    assert_close(positions[0, 0], torch.tensor([0, 1, 1, 3, 4, 5, 6, 6, 8]))
    assert_close(positions[2, 0], torch.arange(9))
    assert_close(positions[:, 1], torch.arange(9).expand(3, -1))


def test_visual_gradients_and_causality_through_the_language_model() -> None:
    model = Qwen4Model(TINY_CONFIG)
    image = torch.randn(3, 16, 16, requires_grad=True)
    tokens = torch.tensor([[65, START, IMAGE, IMAGE, IMAGE, IMAGE, END, 66]])
    output = model(tokens, media=[image], mtp_steps=1)
    with torch.no_grad():
        changed = model(tokens, media=[-image], mtp_steps=1)
        assert_close(output.logits[:, :2], changed.logits[:, :2])
        assert not torch.allclose(output.logits[:, -1], changed.logits[:, -1])
        assert not torch.allclose(output.mtp_logits[0][:, 1], changed.mtp_logits[0][:, 1])
    (output.logits[:, -1].square().mean() + output.mtp_logits[0].square().mean()).backward()
    assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.any()
    for name, parameter in model.vision.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    gradient = model.decoder.embed_tokens.weight.grad
    assert gradient is not None and gradient[65].any() and not gradient[IMAGE].any()


def test_text_only_path_matches_the_decoder() -> None:
    model = Qwen4Model(TINY_CONFIG)
    tokens = torch.tensor([[256, 65, 66, 67]])
    expected = model.decoder(tokens, mtp_steps=1)
    actual = model(tokens, mtp_steps=1)
    assert_close(actual.logits, expected.logits)
    assert_close(actual.mtp_logits, expected.mtp_logits)


def test_media_must_match_each_placeholder_group_in_the_same_row() -> None:
    model = Qwen4Model(TINY_CONFIG)
    image = torch.randn(3, 8, 8)
    video = torch.randn(4, 3, 8, 8)
    with pytest.raises(ValueError, match="missing"):
        model(torch.tensor([[IMAGE]]))
    with pytest.raises(ValueError, match="unused"):
        model(torch.tensor([[65]]), media=[image])
    with pytest.raises(ValueError, match="video"):
        model(torch.tensor([[VIDEO]]), media=[image])
    with pytest.raises(ValueError, match="placeholder"):
        model(torch.tensor([[IMAGE, IMAGE]]), media=[image])
    with pytest.raises(ValueError, match="video"):
        model(torch.tensor([[VIDEO], [VIDEO]]), media=[video])
