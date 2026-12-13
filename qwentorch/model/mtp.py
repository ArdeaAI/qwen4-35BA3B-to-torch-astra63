"""
Extend the decoder with the auxiliary multi-token prediction module.
"""

from torch import Tensor, nn

from qwentorch.model.config import TextConfigType
from qwentorch.model.layers import GatedResidual, RMSNorm, projection


class MultiTokenPrediction(nn.Module):
    """
    Combine the previous residual streams with the next token and run a separate set of decoder layers.
    """

    def __init__(self, config: TextConfigType, layers: nn.ModuleList) -> None:
        super().__init__()
        width = config.hidden_size
        self.stream_shape = (config.hc_count, width)
        self.hidden_norm = RMSNorm(config.hc_count * width, eps=config.rms_norm_eps)
        self.embedding_norm = RMSNorm(width, eps=config.rms_norm_eps)
        self.fc_hidden = projection(width, width, config)
        self.fc_embedding = projection(width, width, config)
        self.layers = layers
        self.readout = GatedResidual(config, final=True)

    def forward(
        self,
        streams: Tensor,
        next_embeddings: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Return the streams for another prediction step and the mixed features for the shared vocabulary head.
        """
        if streams.ndim != 3 or streams.size(-1) != self.hidden_norm.weight.numel():
            raise ValueError("Expected flattened residual streams of shape [batch, length, stream count × hidden size].")
        if next_embeddings.shape != (*streams.shape[:2], self.fc_embedding.in_features):
            raise ValueError("Expected one next-token embedding per set of residual streams.")

        # Normalize all streams together, then apply the same projection to each stream.
        previous = self.hidden_norm(streams).unflatten(-1, self.stream_shape)
        token = self.fc_embedding(self.embedding_norm(next_embeddings))
        streams = (self.fc_hidden(previous) + token.unsqueeze(-2)).flatten(-2)
        for layer in self.layers:
            streams = layer(streams, position_embeddings, attention_mask=attention_mask)
        hidden, _ = self.readout(streams)
        return streams, hidden
