"""MetaModule-compatible Transformer with token-level Top-2 sparse MoE.

This is a Top-2 MoE Transformer (four experts by default), not the original
Top-1 Switch Transformer routing rule. Trainable tensors are registered as
buffers so the repository's MetaModule.params()/update_params() mechanism
can operate on them.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.wideresnet import MetaModule


class MetaLinear(MetaModule):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        weight = torch.empty(out_features, in_features)
        nn.init.xavier_uniform_(weight)
        self.register_buffer("weight", weight.requires_grad_())

        if bias:
            bound = 1.0 / math.sqrt(in_features)
            bias_tensor = torch.empty(out_features).uniform_(-bound, bound)
            self.register_buffer("bias", bias_tensor.requires_grad_())
        else:
            self.register_buffer("bias", None)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)

    def named_leaves(self):
        return [("weight", self.weight), ("bias", self.bias)]


class MetaEmbedding(MetaModule):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        weight = torch.empty(num_embeddings, embedding_dim)
        nn.init.normal_(weight, mean=0.0, std=0.02)
        self.register_buffer("weight", weight.requires_grad_())
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

    def forward(self, input_ids):
        return F.embedding(input_ids, self.weight)

    def named_leaves(self):
        return [("weight", self.weight)]


class MetaLayerNorm(MetaModule):
    def __init__(self, hidden_dim: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = (hidden_dim,)
        self.eps = eps
        self.register_buffer(
            "weight", torch.ones(hidden_dim, requires_grad=True)
        )
        self.register_buffer(
            "bias", torch.zeros(hidden_dim, requires_grad=True)
        )

    def forward(self, x):
        return F.layer_norm(
            x, self.normalized_shape, self.weight, self.bias, self.eps
        )

    def named_leaves(self):
        return [("weight", self.weight), ("bias", self.bias)]


class MetaMLPExpert(MetaModule):
    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.fc1 = MetaLinear(hidden_dim, ffn_dim)
        self.fc2 = MetaLinear(ffn_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class Top2SparseMoE(MetaModule):
    """Token-level sparse MoE: route each valid token to top_k experts."""

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_experts < 2:
            raise ValueError("num_experts must be at least 2.")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be in [1, num_experts].")

        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = MetaLinear(hidden_dim, num_experts)
        self.experts = nn.ModuleList(
            [
                MetaMLPExpert(hidden_dim, ffn_dim, dropout)
                for _ in range(num_experts)
            ]
        )

        self.last_selected_experts = None
        self.last_expert_counts = None
        # Meta input frequency follows the CNN implementation:
        # assignment count divided by valid-token count (sum equals top_k).
        self.last_expert_frequency = None
        # Normalized assignment fraction (sum equals 1), used only by the
        # Switch-style load-balancing auxiliary objective.
        self.last_expert_load_fraction = None
        self.last_load_balance_loss = None
        self.last_valid_token_count = 0

    def forward(self, x, attention_mask):
        batch_size, seq_len, hidden_dim = x.shape
        flat_x = x.reshape(batch_size * seq_len, hidden_dim)
        valid_positions = (
            attention_mask.reshape(-1).to(torch.bool).nonzero(as_tuple=False).squeeze(1)
        )
        valid_x = flat_x.index_select(0, valid_positions)

        if valid_x.size(0) == 0:
            raise ValueError("A batch cannot contain only padding tokens.")

        gate_probs = torch.softmax(self.gate(valid_x), dim=-1)
        topk_probs, selected_experts = torch.topk(
            gate_probs, k=self.top_k, dim=-1
        )
        topk_weights = topk_probs / topk_probs.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)

        output_valid = torch.zeros_like(valid_x)

        for expert_id, expert in enumerate(self.experts):
            selected_positions = torch.nonzero(
                selected_experts == expert_id, as_tuple=False
            )
            if selected_positions.numel() == 0:
                continue

            token_indices = selected_positions[:, 0]
            rank_indices = selected_positions[:, 1]
            expert_inputs = valid_x.index_select(0, token_indices)
            expert_outputs = expert(expert_inputs)
            weights = topk_weights[token_indices, rank_indices].unsqueeze(-1)

            # Match the original project's expert-gradient convention:
            # forward uses the normalized Top-2 gate weight, while the
            # expert parameter gradient is not additionally scaled by it.
            weighted_outputs = (
                expert_outputs
                + expert_outputs.detach() * (weights - 1.0)
            )
            output_valid = output_valid.index_add(
                0, token_indices, weighted_outputs
            )

        output_flat = torch.zeros_like(flat_x).index_copy(
            0, valid_positions, output_valid
        )
        output = output_flat.view(batch_size, seq_len, hidden_dim)

        counts = torch.bincount(
            selected_experts.reshape(-1), minlength=self.num_experts
        ).to(device=x.device, dtype=torch.float32)
        # Keep two distinct scales:
        # - Meta feature: count / valid-token-count, matching the CNN code;
        #   each token contributes top_k assignments, so the vector sums to top_k.
        # - Auxiliary balancing fraction: count / (valid-token-count * top_k),
        #   so the vector sums to 1 as required by the balancing objective.
        expert_activation_frequency = counts / float(valid_x.size(0))
        expert_load_fraction = counts / float(valid_x.size(0) * self.top_k)
        router_probability = gate_probs.mean(dim=0)

        # Switch-style auxiliary balancing objective, adapted for Top-2 routing.
        load_balance_loss = self.num_experts * torch.sum(
            expert_load_fraction.detach() * router_probability
        )

        self.last_selected_experts = selected_experts.detach()
        self.last_expert_counts = counts.detach()
        self.last_expert_frequency = expert_activation_frequency.detach()
        self.last_expert_load_fraction = expert_load_fraction.detach()
        self.last_load_balance_loss = load_balance_loss
        self.last_valid_token_count = int(valid_x.size(0))

        return output


class MetaSelfAttention(MetaModule):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = MetaLinear(hidden_dim, hidden_dim)
        self.k_proj = MetaLinear(hidden_dim, hidden_dim)
        self.v_proj = MetaLinear(hidden_dim, hidden_dim)
        self.out_proj = MetaLinear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x):
        batch_size, seq_len, _ = x.shape
        return (
            x.view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

    def forward(self, x, attention_mask):
        query = self._split_heads(self.q_proj(x))
        key = self._split_heads(self.k_proj(x))
        value = self._split_heads(self.v_proj(x))

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        key_mask = attention_mask[:, None, None, :].to(torch.bool)
        scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)

        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        context = torch.matmul(attention, value)
        context = (
            context.transpose(1, 2)
            .contiguous()
            .view(x.size(0), x.size(1), self.hidden_dim)
        )
        return self.out_proj(context)


class MetaMoEEncoderLayer(MetaModule):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_experts: int,
        top_k: int,
        dropout: float,
    ):
        super().__init__()
        self.attention = MetaSelfAttention(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.moe = Top2SparseMoE(
            hidden_dim=hidden_dim,
            ffn_dim=ffn_dim,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
        )
        self.norm1 = MetaLayerNorm(hidden_dim)
        self.norm2 = MetaLayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attention_mask):
        attention_output = self.attention(x, attention_mask)
        x = self.norm1(x + self.dropout1(attention_output))

        moe_output = self.moe(x, attention_mask)
        x = self.norm2(x + self.dropout2(moe_output))
        return x


class Top2MoETransformer(MetaModule):
    """Small Transformer encoder for multi-class text classification with Top-2 MoE."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 4,
        max_length: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 256,
        num_layers: int = 2,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_length = max_length
        self.num_experts = num_experts
        self.top_k = top_k

        self.token_embedding = MetaEmbedding(vocab_size, hidden_dim)
        self.position_embedding = MetaEmbedding(max_length, hidden_dim)
        self.embedding_norm = MetaLayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            [
                MetaMoEEncoderLayer(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = MetaLayerNorm(hidden_dim)
        self.classifier_dropout = nn.Dropout(dropout)
        self.classifier = MetaLinear(hidden_dim, num_classes)

        self.last_load_balance_loss = None
        self.last_expert_counts = []
        self.last_expert_frequencies = []
        self.last_valid_token_counts = []
        self.last_expert_frequency = None

    def forward(self, input_ids, attention_mask):
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch_size, seq_len].")
        if input_ids.size(1) > self.max_length:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds "
                f"max_length={self.max_length}."
            )

        batch_size, seq_len = input_ids.shape
        position_ids = torch.arange(
            seq_len, device=input_ids.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        x = self.token_embedding(input_ids)
        x = x + self.position_embedding(position_ids)
        x = self.embedding_norm(self.embedding_dropout(x))

        load_balance_losses = []
        self.last_expert_counts = []
        self.last_expert_frequencies = []
        self.last_valid_token_counts = []

        for layer in self.layers:
            x = layer(x, attention_mask)
            load_balance_losses.append(layer.moe.last_load_balance_loss)
            self.last_expert_counts.append(layer.moe.last_expert_counts)
            self.last_expert_frequencies.append(
                layer.moe.last_expert_frequency
            )
            self.last_valid_token_counts.append(
                layer.moe.last_valid_token_count
            )

        self.last_load_balance_loss = torch.stack(
            load_balance_losses
        ).mean()
        self.last_expert_frequency = torch.stack(
            self.last_expert_frequencies
        ).mean(dim=0)

        x = self.final_norm(x)
        cls_representation = x[:, 0]
        logits = self.classifier(
            self.classifier_dropout(cls_representation)
        )
        return logits
