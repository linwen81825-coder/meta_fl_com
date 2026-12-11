"""Small from-scratch Top-2 Switch Transformer for text classification.

Architecture:
- two encoder blocks, hidden size 256, four attention heads;
- one sparse MoE FFN in the final encoder block;
- four Top-2 routed experts;
- every expert owns both its FFN and its independent classification head;
- the same client/expert MetaNet weight is therefore applied to both parts
  because both parameter sets live below the same expert module.

The tokenizer may be loaded from a public Switch checkpoint, but no model
configuration or model weights are loaded from that checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SwitchTransformersConfig, SwitchTransformersEncoderModel


TEXT_SWITCH_NUM_LAYERS = 2
TEXT_SWITCH_NUM_SPARSE_LAYERS = 1
TEXT_SWITCH_D_MODEL = 256
TEXT_SWITCH_D_FF = 512
TEXT_SWITCH_NUM_HEADS = 4
TEXT_SWITCH_NUM_EXPERTS = 4
TEXT_SWITCH_TOP_K = 2


def build_small_switch_config(
    vocab_size,
    pad_token_id=0,
    eos_token_id=1,
    num_layers=TEXT_SWITCH_NUM_LAYERS,
    d_model=TEXT_SWITCH_D_MODEL,
    d_ff=TEXT_SWITCH_D_FF,
    num_heads=TEXT_SWITCH_NUM_HEADS,
    num_experts=TEXT_SWITCH_NUM_EXPERTS,
    num_sparse_encoder_layers=TEXT_SWITCH_NUM_SPARSE_LAYERS,
    dropout=0.1,
):
    """Create a compact Switch encoder config without loading a model config."""
    if num_experts != TEXT_SWITCH_NUM_EXPERTS:
        raise ValueError("This experiment fixes the expert count at four.")
    if num_layers != 2 or num_sparse_encoder_layers != 1:
        raise ValueError("The initial experiment fixes two encoder layers and one sparse layer.")
    if d_model % num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads.")

    config = SwitchTransformersConfig(
        vocab_size=int(vocab_size),
        d_model=int(d_model),
        d_kv=int(d_model // num_heads),
        d_ff=int(d_ff),
        num_heads=int(num_heads),
        num_layers=int(num_layers),
        num_decoder_layers=int(num_layers),
        num_experts=int(num_experts),
        expert_capacity=128,
        num_sparse_encoder_layers=int(num_sparse_encoder_layers),
        # The decoder is not instantiated by SwitchTransformersEncoderModel.
        # Keep a valid non-zero value because the shared config also defines
        # decoder sparse-step metadata.
        num_sparse_decoder_layers=1,
        router_bias=False,
        router_jitter_noise=0.0,
        router_ignore_padding_tokens=True,
        dropout_rate=float(dropout),
        feed_forward_proj="relu",
        pad_token_id=int(pad_token_id),
        eos_token_id=int(eos_token_id),
        decoder_start_token_id=int(pad_token_id),
        use_cache=False,
    )
    config.encoder_sparse_step = max(
        1, config.num_layers // config.num_sparse_encoder_layers
    )
    config.decoder_sparse_step = max(
        1, config.num_decoder_layers // config.num_sparse_decoder_layers
    )
    config.use_cache = False
    return config


def _top2_sparse_forward(self, hidden_states):
    """Top-2 token dispatch with padding-aware statistics."""
    batch_size, sequence_length, hidden_size = hidden_states.shape
    flat_hidden = hidden_states.reshape(-1, hidden_size)

    router_logits = self.router.classifier(
        flat_hidden.to(self.router.classifier.weight.dtype)
    )
    router_probs = torch.softmax(router_logits.float(), dim=-1)
    top_weights, top_indices = torch.topk(
        router_probs, k=TEXT_SWITCH_TOP_K, dim=-1
    )
    top_weights = top_weights / top_weights.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-12)

    active_mask = getattr(self, "_active_attention_mask", None)
    if active_mask is None:
        valid_tokens = torch.ones(
            flat_hidden.shape[0], dtype=torch.bool, device=flat_hidden.device
        )
    else:
        valid_tokens = active_mask.reshape(-1).to(
            device=flat_hidden.device, dtype=torch.bool
        )

    one_hot = F.one_hot(
        top_indices, num_classes=self.router.num_experts
    ).to(dtype=torch.float32)
    valid_float = valid_tokens.unsqueeze(-1).to(dtype=torch.float32)
    expert_token_counts = (one_hot * valid_float.unsqueeze(1)).sum(dim=(0, 1))
    valid_token_count = valid_tokens.sum().clamp_min(1)
    activation_frequency = (
        expert_token_counts / valid_token_count.to(dtype=torch.float32)
    )

    # Keep the original straight-through expert-gradient convention:
    # gate weights affect the forward value and router gradient, but do not
    # scale the gradient received by the expert FFN.
    hidden_output = torch.zeros_like(flat_hidden)
    for expert_id in range(self.router.num_experts):
        positions = torch.nonzero(
            (top_indices == expert_id) & valid_tokens.unsqueeze(1),
            as_tuple=False,
        )
        if positions.numel() == 0:
            continue

        token_ids = positions[:, 0]
        rank_ids = positions[:, 1]
        expert = self.experts[f"expert_{expert_id}"]
        expert_input = flat_hidden.index_select(0, token_ids)
        expert_output = expert(expert_input)

        gate = top_weights[token_ids, rank_ids].to(
            dtype=expert_output.dtype
        ).unsqueeze(-1)
        straight_through_output = (
            expert_output
            + expert_output.detach() * (gate - 1.0)
        )
        hidden_output = hidden_output.index_add(
            0, token_ids, straight_through_output
        )

    # Frequency is normalized by valid token count, so its sum is Top-K (=2).
    # The load-balancing fraction instead uses valid_token_count * Top-K.
    expert_fraction = expert_token_counts / (
        valid_token_count.to(dtype=torch.float32) * TEXT_SWITCH_TOP_K
    )
    mean_router_probability = (
        router_probs * valid_float
    ).sum(dim=0) / valid_token_count.to(dtype=torch.float32)
    load_balance_loss = self.router.num_experts * torch.sum(
        expert_fraction * mean_router_probability
    )

    self.last_selected_experts = top_indices.detach().reshape(
        batch_size, sequence_length, TEXT_SWITCH_TOP_K
    )
    self.last_activation_frequency = activation_frequency.detach()
    # Keep this graph-connected until the model has applied the expert heads.
    self.last_routing_weights = top_weights.reshape(
        batch_size, sequence_length, TEXT_SWITCH_TOP_K
    )
    self.last_load_balance_loss = load_balance_loss
    return hidden_output.reshape(batch_size, sequence_length, hidden_size)


class SwitchTop2TextClassifier(nn.Module):
    """Small Switch encoder with an independent classifier in every expert."""

    def __init__(
        self,
        num_classes,
        vocab_size,
        pad_token_id=0,
        eos_token_id=1,
        num_experts=TEXT_SWITCH_NUM_EXPERTS,
        num_layers=TEXT_SWITCH_NUM_LAYERS,
        d_model=TEXT_SWITCH_D_MODEL,
        d_ff=TEXT_SWITCH_D_FF,
        num_heads=TEXT_SWITCH_NUM_HEADS,
        dropout=0.1,
    ):
        super().__init__()
        if num_experts != TEXT_SWITCH_NUM_EXPERTS:
            raise ValueError("This experiment fixes num_experts=4.")

        self.model_config = build_small_switch_config(
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            num_layers=num_layers,
            d_model=d_model,
            d_ff=d_ff,
            num_heads=num_heads,
            num_experts=num_experts,
            num_sparse_encoder_layers=TEXT_SWITCH_NUM_SPARSE_LAYERS,
            dropout=dropout,
        )
        self.num_classes = int(num_classes)
        self.num_experts = int(num_experts)
        self.classifier_dropout = nn.Dropout(float(dropout))
        self.encoder = SwitchTransformersEncoderModel(self.model_config)

        self.sparse_layers = []
        for layer_id, block in enumerate(self.encoder.encoder.block):
            feed_forward_layer = block.layer[-1]
            if not getattr(feed_forward_layer, "is_sparse", False):
                continue

            sparse_mlp = feed_forward_layer.mlp
            for expert_id in range(self.num_experts):
                expert = sparse_mlp.experts[f"expert_{expert_id}"]
                # The classification head is deliberately registered inside
                # the expert module. It is consequently grouped and aggregated
                # with the corresponding expert FFN parameters.
                expert.classifier = nn.Linear(d_model, self.num_classes)

            sparse_mlp.forward = _top2_sparse_forward.__get__(
                sparse_mlp, type(sparse_mlp)
            )
            sparse_mlp.last_selected_experts = None
            sparse_mlp.last_activation_frequency = None
            sparse_mlp.last_routing_weights = None
            sparse_mlp.last_load_balance_loss = None
            self.sparse_layers.append((layer_id, sparse_mlp))

        if len(self.sparse_layers) != TEXT_SWITCH_NUM_SPARSE_LAYERS:
            raise RuntimeError(
                "Expected exactly one sparse encoder layer, found "
                f"{len(self.sparse_layers)}."
            )

        self.sparse_layer_id = self.sparse_layers[-1][0]

    @property
    def classification_moe(self):
        # Return the already-registered encoder submodule without registering
        # a second alias in nn.Module (which would duplicate state_dict keys).
        return self.sparse_layers[-1][1]

    def _classify_with_routed_experts(self, hidden_states, attention_mask):
        batch_size, sequence_length, hidden_size = hidden_states.shape
        flat_hidden = hidden_states.reshape(-1, hidden_size)
        valid_tokens = attention_mask.reshape(-1).to(
            device=hidden_states.device, dtype=torch.bool
        )

        selected = self.classification_moe.last_selected_experts.reshape(
            -1, TEXT_SWITCH_TOP_K
        )
        routing_weights = self.classification_moe.last_routing_weights.reshape(
            -1, TEXT_SWITCH_TOP_K
        )

        token_logits = hidden_states.new_zeros(
            flat_hidden.shape[0], self.num_classes
        )
        for expert_id in range(self.num_experts):
            positions = torch.nonzero(
                (selected == expert_id) & valid_tokens.unsqueeze(1),
                as_tuple=False,
            )
            if positions.numel() == 0:
                continue

            token_ids = positions[:, 0]
            rank_ids = positions[:, 1]
            expert = self.classification_moe.experts[
                f"expert_{expert_id}"
            ]
            expert_features = self.classifier_dropout(
                flat_hidden.index_select(0, token_ids)
            )
            expert_logits = expert.classifier(expert_features)

            # The same Top-2 gate weights combine expert predictions.
            # As with the FFN, the straight-through form prevents gate weights
            # from shrinking the expert classifier's parameter gradients.
            gate = routing_weights[token_ids, rank_ids].to(
                dtype=expert_logits.dtype
            ).unsqueeze(-1)
            weighted_logits = (
                expert_logits
                + expert_logits.detach() * (gate - 1.0)
            )
            token_logits = token_logits.index_add(
                0, token_ids, weighted_logits
            )

        # The output graph already contains the routing weights. Detach the
        # diagnostic attribute so it does not retain the just-used graph.
        self.classification_moe.last_routing_weights = (
            self.classification_moe.last_routing_weights.detach()
        )
        return token_logits.reshape(
            batch_size, sequence_length, self.num_classes
        )

    def forward(self, input_ids, attention_mask):
        for _, sparse_mlp in self.sparse_layers:
            sparse_mlp._active_attention_mask = attention_mask

        encoded = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        token_logits = self._classify_with_routed_experts(
            encoded.last_hidden_state, attention_mask
        )

        mask = attention_mask.unsqueeze(-1).to(token_logits.dtype)
        pooled_logits = (token_logits * mask).sum(dim=1) / mask.sum(
            dim=1
        ).clamp_min(1.0)
        return pooled_logits.float()

    def expert_statistics(self):
        frequencies = []
        losses = []
        for _, sparse_mlp in self.sparse_layers:
            frequencies.append(sparse_mlp.last_activation_frequency)
            losses.append(sparse_mlp.last_load_balance_loss)
        return frequencies, losses

    def named_expert_parameter_groups(self):
        """Return (encoder_block_id, expert_id) -> all expert-owned parameters."""
        groups = {}
        marker = ".mlp.experts.expert_"
        for name, parameter in self.named_parameters():
            if marker not in name:
                continue
            suffix = name.split(marker, 1)[1]
            expert_id = int(suffix.split(".", 1)[0])
            layer_id = int(name.split(".block.", 1)[1].split(".", 1)[0])
            groups.setdefault((layer_id, expert_id), []).append(
                (name, parameter)
            )

        for layer_id, _ in self.sparse_layers:
            for expert_id in range(self.num_experts):
                group = groups.get((layer_id, expert_id), [])
                if not any(name.endswith("classifier.weight") for name, _ in group):
                    raise RuntimeError(
                        f"Expert {expert_id} in block {layer_id} has no classifier head."
                    )
        return groups
