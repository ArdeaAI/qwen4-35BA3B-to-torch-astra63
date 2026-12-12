from dataclasses import replace

import pytest

from qwentorch.model.config import FULL_CONFIG, TINY_CONFIG


def test_full_dimensions_match_qwen4_35b_a3b() -> None:
    text = FULL_CONFIG.text_config
    assert (text.vocab_size, text.hidden_size, text.max_position_embeddings) == (248_320, 2048, 1_048_576)
    assert (text.linear_num_key_heads, text.linear_num_value_heads) == (16, 32)
    assert (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (16, 2, 256)
    assert (text.rotary_dim, text.indexer_head_dim, text.indexer_budget) == (64, 128, 2048)
    assert (text.num_experts, text.num_experts_per_tok, text.shared_expert_intermediate_size) == (256, 8, 512)
    assert (text.hc_count, text.hc_lowrank, text.ngram_vocab_size_base) == (4, 256, 10_000_000)

    vision = FULL_CONFIG.vision_config
    assert (vision.depth, vision.hidden_size, vision.num_heads, vision.intermediate_size) == (27, 1152, 16, 4304)


def test_tiny_keeps_one_complete_decoder_block() -> None:
    tiny = TINY_CONFIG.text_config
    assert (tiny.num_hidden_layers, tiny.hidden_size, tiny.max_position_embeddings) == (4, 64, 512)
    assert tiny.layer_types == ("linear_attention", "linear_attention", "linear_attention", "indexed_attention")
    assert FULL_CONFIG.text_config.layer_types == tiny.layer_types * 10
    assert tiny.indexer_budget < tiny.max_position_embeddings
    assert tiny.ngram_vocab_size_base < FULL_CONFIG.text_config.ngram_vocab_size_base

    for config in (FULL_CONFIG, TINY_CONFIG):
        text = config.text_config
        assert text.ple_layer_ids == (2,)
        assert text.mtp_layer_types == ("indexed_attention",)
        assert text.hidden_act == "silu"
        assert config.vision_config.hidden_act == "gelu_pytorch_tanh"
        assert config.vision_config.out_hidden_size == text.hidden_size


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("linear_key_head_dim", 0),
        ("linear_num_key_heads", 3),
        ("num_key_value_heads", 0),
        ("indexer_budget", 31),
        ("indexer_head_dim", 4),
        ("mrope_section", (1, 1, 1)),
        ("num_experts_per_tok", 9),
        ("ple_layer_ids", (0,)),
        ("ple_layer_ids", (4,)),
        ("ple_embed_dim", 63),
        ("make_ngram_vocab_size_divisible_by", 0),
    ],
)
def test_invalid_text_dimensions(field: str, value: int | tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=field):
        replace(TINY_CONFIG.text_config, **{field: value})


def test_vision_must_fit_the_decoder() -> None:
    with pytest.raises(ValueError, match="square grid"):
        replace(TINY_CONFIG.vision_config, num_position_embeddings=63)
    with pytest.raises(ValueError, match="out_hidden_size"):
        replace(TINY_CONFIG, vision_config=FULL_CONFIG.vision_config)
    with pytest.raises(ValueError, match="token"):
        replace(TINY_CONFIG, image_token_id=TINY_CONFIG.text_config.vocab_size)
    with pytest.raises(ValueError, match="distinct"):
        replace(TINY_CONFIG, video_token_id=TINY_CONFIG.image_token_id)
