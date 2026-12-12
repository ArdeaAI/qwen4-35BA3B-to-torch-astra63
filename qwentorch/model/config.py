"""
Define the full Qwen4-35B-A3B architecture and its smaller counterpart for local experiments.

Full dimensions follow Qwen's published configuration at
https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
"""

from dataclasses import dataclass
from math import isqrt
from typing import Literal

type LayerType = Literal["linear_attention", "indexed_attention"]

# The checkpoint calls the fourth layer "full_attention", but its indexer selects sparse blocks.
_DECODER_BLOCK: tuple[LayerType, ...] = ("linear_attention", "linear_attention", "linear_attention", "indexed_attention")


def _is_positive_multiple(value: int, divisor: int) -> bool:
    return value > 0 and divisor > 0 and value % divisor == 0


@dataclass(frozen=True, kw_only=True)
class TextConfigType:
    """
    Dimensions of the language model, grouped by the modules that consume them.
    """

    vocab_size: int = 248_320
    bos_token_id: int = 248_044
    eos_token_id: int = 248_044
    hidden_size: int = 2048
    max_position_embeddings: int = 1_048_576
    layer_types: tuple[LayerType, ...] = _DECODER_BLOCK * 10
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = False

    # Gated residual streams and their low-rank mixing projection.
    hc_count: int = 4
    hc_lowrank: int = 256

    # Per-layer embeddings (PLE) use one-based layer numbers in the checkpoint.
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512

    # Gated DeltaNet.
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    # Qwen Sparse Attention. The indexer budget counts tokens before block compression.
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attention_bias: bool = False
    attention_dropout: float = 0.0
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # Interleaved rotary frequency pairs for time, height, and width.
    rope_theta: int = 10_000_000
    partial_rotary_factor: float = 0.25
    mrope_section: tuple[int, int, int] = (11, 11, 10)

    # Routed and shared experts.
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    router_aux_loss_coef: float = 0.001

    # Multi-token prediction shares the decoder's input embeddings.
    mtp_layer_types: tuple[LayerType, ...] = ("indexed_attention",)
    mtp_use_dedicated_embeddings: bool = False

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)

    @property
    def rotary_dim(self) -> int:
        return 2 * sum(self.mrope_section)

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.max_position_embeddings <= 0 or not self.layer_types:
            raise ValueError("The decoder needs a positive hidden size, context length, and layer count.")
        if any(layer not in _DECODER_BLOCK for layer in self.layer_types + self.mtp_layer_types):
            raise ValueError("Decoder and MTP layers must use linear_attention or indexed_attention.")
        if not all(0 <= token < self.vocab_size for token in (self.bos_token_id, self.eos_token_id)):
            raise ValueError("Text boundary tokens must fit in the vocabulary.")
        if self.hc_count < 2 or self.hc_lowrank <= 0:
            raise ValueError("Gated residuals require multiple streams and a positive mixing rank.")

        if min(self.linear_key_head_dim, self.linear_value_head_dim, self.linear_conv_kernel_dim) <= 0:
            raise ValueError("linear_key_head_dim, linear_value_head_dim, and linear_conv_kernel_dim must be positive.")
        if not _is_positive_multiple(self.linear_num_value_heads, self.linear_num_key_heads):
            raise ValueError("linear_num_value_heads must be a positive multiple of linear_num_key_heads.")
        if not _is_positive_multiple(self.num_attention_heads, self.num_key_value_heads):
            raise ValueError("num_attention_heads must be a positive multiple of num_key_value_heads.")
        if self.indexer_n_heads <= 0 or self.indexer_kv_heads != 1:
            raise ValueError("The sparse indexer requires query heads and exactly one shared key head.")
        if not _is_positive_multiple(self.indexer_budget, self.indexer_compress_ratio):
            raise ValueError("indexer_budget must be a positive multiple of indexer_compress_ratio.")
        if len(self.mrope_section) != 3 or min(self.mrope_section) <= 0 or self.rotary_dim != self.head_dim * self.partial_rotary_factor:
            raise ValueError("mrope_section must cover the rotary portion of each attention head in pairs.")
        if self.rotary_dim > self.indexer_head_dim or self.rotary_dim > self.head_dim:
            raise ValueError("The rotary dimensions must fit both head_dim and indexer_head_dim.")

        if not 1 <= self.num_experts_per_tok <= self.num_experts:
            raise ValueError("num_experts_per_tok must be between one and num_experts.")
        if min(self.moe_intermediate_size, self.shared_expert_intermediate_size) <= 0:
            raise ValueError("Routed and shared expert widths must be positive.")

        if min(self.ngram_vocab_size_base, self.make_ngram_vocab_size_divisible_by) <= 0:
            raise ValueError("ngram_vocab_size_base and make_ngram_vocab_size_divisible_by must be positive.")
        if self.ngram_size < 2 or self.ple_conv_kernel_size <= 0:
            raise ValueError("Per-layer embeddings need at least bigrams and a positive convolution kernel size.")
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if not _is_positive_multiple(self.ple_embed_dim, ngram_heads):
            raise ValueError("ple_embed_dim must be a positive multiple of the total number of n-gram heads.")
        for layer_id in self.ple_layer_ids:
            if not 1 <= layer_id <= self.num_hidden_layers or self.layer_types[layer_id - 1] != "linear_attention":
                raise ValueError("ple_layer_ids must refer to one-based Gated DeltaNet layers.")


@dataclass(frozen=True, kw_only=True)
class VisionConfigType:
    """
    Patch geometry, vision transformer dimensions, and the projection into text embedding space.
    """

    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    intermediate_size: int = 4304
    hidden_act: str = "gelu_pytorch_tanh"
    initializer_range: float = 0.02
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2048

    def __post_init__(self) -> None:
        if min(self.depth, self.num_heads, self.hidden_size, self.intermediate_size, self.out_hidden_size) <= 0:
            raise ValueError("Vision depth, head count, and widths must be positive.")
        if self.hidden_size % (4 * self.num_heads):
            raise ValueError("Each vision head needs pairs of rotary dimensions for both spatial axes.")
        if min(self.in_channels, self.patch_size, self.temporal_patch_size, self.spatial_merge_size) <= 0:
            raise ValueError("Vision patch dimensions must be positive.")
        if self.num_position_embeddings <= 0 or isqrt(self.num_position_embeddings) ** 2 != self.num_position_embeddings:
            raise ValueError("num_position_embeddings must form a square grid.")


@dataclass(frozen=True, kw_only=True)
class Qwen4ConfigType:
    """
    Connect the text and vision configurations through a shared embedding width and vocabulary.
    """

    text_config: TextConfigType = TextConfigType()
    vision_config: VisionConfigType = VisionConfigType()
    vision_start_token_id: int = 248_053
    vision_end_token_id: int = 248_054
    image_token_id: int = 248_056
    video_token_id: int = 248_057

    def __post_init__(self) -> None:
        text = self.text_config
        if self.vision_config.out_hidden_size != text.hidden_size:
            raise ValueError("Vision out_hidden_size must match the text hidden_size.")
        tokens = (self.vision_start_token_id, self.vision_end_token_id, self.image_token_id, self.video_token_id)
        if not all(0 <= token < text.vocab_size for token in tokens):
            raise ValueError("Vision tokens must fit in the text vocabulary.")
        if len(set(tokens)) != len(tokens) or set(tokens).intersection((text.bos_token_id, text.eos_token_id)):
            raise ValueError("Vision tokens must be distinct from each other and the text boundary tokens.")


FULL_CONFIG = Qwen4ConfigType()

# Reserve IDs 0 through 255 for raw bytes, 256 for text boundaries, and 257 through 260 for vision.
TINY_CONFIG = Qwen4ConfigType(
    text_config=TextConfigType(
        vocab_size=261,
        bos_token_id=256,
        eos_token_id=256,
        hidden_size=64,
        max_position_embeddings=512,
        layer_types=_DECODER_BLOCK,
        hc_lowrank=8,
        ple_embed_dim=64,
        heads_per_ngram=2,
        ngram_vocab_size_base=1024,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_budget=32,
        mrope_section=(2, 1, 1),
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    ),
    vision_config=VisionConfigType(
        depth=2,
        hidden_size=32,
        num_heads=4,
        intermediate_size=128,
        patch_size=4,
        num_position_embeddings=64,
        out_hidden_size=64,
    ),
    vision_start_token_id=257,
    vision_end_token_id=258,
    image_token_id=259,
    video_token_id=260,
)
