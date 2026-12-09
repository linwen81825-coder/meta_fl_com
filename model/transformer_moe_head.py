"""Transformer encoder with the original CNN-style sample-level Top-2 MoE head.

This is the faithful CNN-to-text port used to isolate the Meta-FL update rule:
dense Transformer FFN layers form the backbone; one four-expert Top-2 MoE
classifier head is retained at the end, as in SmallMetaConvNet.fc.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.switch_transformer import (
    MetaEmbedding,
    MetaLayerNorm,
    MetaLinear,
    MetaSelfAttention,
)
from model.wideresnet import MetaModule, MetaMoEHead


class MetaTransformerFeedForward(MetaModule):
    """Dense Transformer FFN; MoE remains in the final classifier head."""

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.fc1 = MetaLinear(hidden_dim, ffn_dim)
        self.fc2 = MetaLinear(ffn_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class MetaTransformerEncoderLayer(MetaModule):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.attention = MetaSelfAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.feed_forward = MetaTransformerFeedForward(
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )
        self.norm1 = MetaLayerNorm(hidden_dim)
        self.norm2 = MetaLayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attention_mask):
        attention_output = self.attention(x, attention_mask)
        x = self.norm1(x + self.dropout1(attention_output))
        ffn_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        return x


class MetaTransformerMoEHeadClassifier(MetaModule):
    """Transformer backbone + one sample-level Top-2 MoE classification head.

    The `fc` attribute and `fc.experts.<id>` parameter names intentionally
    match the original SmallMetaConvNet so the expert aggregation rule can be
    ported without changing its parameter-selection logic.
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        max_length: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 256,
        num_layers: int = 2,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        if num_experts != 4 or top_k != 2:
            raise ValueError("The faithful port is configured for 4 experts and Top-2 routing.")

        self.max_length = max_length
        self.num_experts = num_experts
        self.top_k = top_k

        self.token_embedding = MetaEmbedding(vocab_size, hidden_dim)
        self.position_embedding = MetaEmbedding(max_length, hidden_dim)
        self.embedding_norm = MetaLayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                MetaTransformerEncoderLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = MetaLayerNorm(hidden_dim)
        self.classifier_dropout = nn.Dropout(dropout)

        # Same single sample-level MoE head used by the original CNN.
        self.fc = MetaMoEHead(
            input_dim=hidden_dim,
            num_classes=num_classes,
            num_experts=num_experts,
            expert_hidden_dim=expert_hidden_dim,
            top_k=top_k,
        )
        self.last_load_balance_loss = None

    def forward(self, input_ids, attention_mask):
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch_size, seq_len].")
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
        if input_ids.size(1) > self.max_length:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds max_length={self.max_length}."
            )

        batch_size, seq_len = input_ids.shape
        position_ids = torch.arange(
            seq_len, device=input_ids.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        x = self.token_embedding(input_ids)
        x = x + self.position_embedding(position_ids)
        x = self.embedding_norm(self.embedding_dropout(x))

        for layer in self.layers:
            x = layer(x, attention_mask)

        x = self.final_norm(x)
        # bert-base-uncased inserts [CLS] at token position zero.
        sentence_representation = x[:, 0]
        logits = self.fc(self.classifier_dropout(sentence_representation))
        self.last_load_balance_loss = self.fc.last_load_balance_loss
        return logits
