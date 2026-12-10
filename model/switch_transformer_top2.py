"""Switch Transformer encoder with Top-2 token routing.

Uses Hugging Face SwitchTransformers encoder blocks and experts. Sparse FFN
layers are patched to Top-2 while retaining the original Switch parameters.
The classifier is a shared linear head. Expert parameter names remain
encoder.block.<layer>.layer.1.mlp.experts.expert_<id>.* for Meta-FL grouping.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, SwitchTransformersEncoderModel


# Shared architecture for both initialization modes.
# Only encoder depth and sparse-layer count are reduced. Checkpoint dimensions
# (hidden size, heads, FFN width, vocabulary) stay compatible; four experts
# and Top-2 routing remain the experiment's fixed Meta-FL design.
TEXT_SWITCH_NUM_LAYERS = 4
TEXT_SWITCH_NUM_SPARSE_LAYERS = 2


def configure_shared_switch_config(config, num_experts=4):
    """Apply one identical lightweight architecture to pretrained and scratch runs."""
    if num_experts != 4:
        raise ValueError("This migration keeps num_experts=4.")

    config.num_layers = TEXT_SWITCH_NUM_LAYERS
    config.num_sparse_encoder_layers = TEXT_SWITCH_NUM_SPARSE_LAYERS
    # AutoConfig.__post_init__ computed this from the original 12/6 config.
    # Recompute it after changing depth so sparse blocks remain at indices 1, 3.
    config.encoder_sparse_step = (
        config.num_layers // config.num_sparse_encoder_layers
    )
    config.num_experts = num_experts
    config.router_jitter_noise = 0.0
    config.router_ignore_padding_tokens = True
    config.use_cache = False
    return config


def _top2_sparse_forward(self, hidden_states):
    batch, seq_len, hidden = hidden_states.shape
    flat = hidden_states.reshape(-1, hidden)
    logits = self.router.classifier(flat.to(self.router.classifier.weight.dtype))
    probs = torch.softmax(logits.float(), dim=-1).to(flat.dtype)
    top_probs, top_indices = torch.topk(probs, k=2, dim=-1)
    top_weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    active_mask = getattr(self, "_active_attention_mask", None)
    if active_mask is None:
        valid = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device)
    else:
        valid = active_mask.reshape(-1).to(device=flat.device, dtype=torch.bool)

    one_hot = F.one_hot(top_indices, num_classes=self.router.num_experts).to(flat.dtype)
    counts = (one_hot.sum(dim=1) * valid.unsqueeze(-1)).sum(dim=0)
    denom = valid.sum().clamp_min(1).to(flat.dtype)
    activation_frequency = counts / denom

    # Preserve the original model's straight-through expert-gradient rule:
    # forward is gate-weighted, expert parameter gradient is not gate-scaled.
    output = torch.zeros_like(flat)
    for expert_id in range(self.router.num_experts):
        positions = torch.nonzero(top_indices == expert_id, as_tuple=False)
        if positions.numel() == 0:
            continue
        # Keep token indices and top-2 rank indices aligned while excluding padding.
        positions = torch.nonzero((top_indices == expert_id) & valid.unsqueeze(1), as_tuple=False)
        token_ids, rank_ids = positions[:, 0], positions[:, 1]
        if token_ids.numel() == 0:
            continue
        expert = self.experts[f"expert_{expert_id}"]
        expert_out = expert(flat.index_select(0, token_ids))
        gate = top_weights[token_ids, rank_ids].unsqueeze(-1)
        st_out = expert_out + expert_out.detach() * (gate - 1.0)
        output = output.index_add(0, token_ids, st_out)

    self.last_selected_experts = top_indices.detach().reshape(batch, seq_len, 2)
    self.last_activation_frequency = activation_frequency.detach()
    self.last_routing_weights = top_weights.detach()
    # Keep the original coefficient unchanged: this auxiliary term is logged
    # but multiplied by load_balance_coef=0 in the baseline training protocol.
    expert_fraction = counts / (valid.sum().clamp_min(1) * 2).to(flat.dtype)
    mean_prob = (probs * valid.unsqueeze(-1)).sum(dim=0) / denom
    self.last_load_balance_loss = (
        self.router.num_experts * (expert_fraction * mean_prob).sum()
    )
    return output.reshape(batch, seq_len, hidden)


class SwitchTop2TextClassifier(nn.Module):
    def __init__(
        self,
        num_classes,
        model_name="google/switch-base-8",
        initialization="pretrained",
        num_experts=4,
        dropout=0.1,
    ):
        super().__init__()
        if num_experts != 4:
            raise ValueError("This migration keeps the original num_experts=4.")
        if initialization not in {"pretrained", "scratch"}:
            raise ValueError("initialization must be pretrained or scratch")

        # Apply the exact same 4-layer / 2-sparse-layer configuration before
        # either initialization path. Pretrained and scratch differ only in
        # whether compatible checkpoint tensors are loaded.
        config = configure_shared_switch_config(
            AutoConfig.from_pretrained(model_name), num_experts=num_experts
        )
        self.model_config = config
        if initialization == "scratch":
            self.encoder = SwitchTransformersEncoderModel(config)
        else:
            self.encoder = SwitchTransformersEncoderModel.from_pretrained(
                model_name,
                config=config,
                ignore_mismatched_sizes=True,
            )

        # Keep the full model in FP32. The public Switch checkpoint may be
        # stored/loaded as BF16, while the newly initialized classifier head
        # is FP32. More importantly, the original Meta-FL update path computes
        # and aggregates full-precision gradients; do not silently introduce
        # mixed-precision behavior in this faithful migration.
        self.encoder = self.encoder.float()

        self.num_experts = num_experts
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.d_model, num_classes)

        # Patch only sparse FFN forward functions. Architecture, attention,
        # encoder depth, and expert MLP definitions remain Hugging Face Switch.
        self.sparse_layers = []
        for layer_id, block in enumerate(self.encoder.encoder.block):
            ff = block.layer[-1]
            if getattr(ff, "is_sparse", False):
                sparse_mlp = ff.mlp
                sparse_mlp.forward = _top2_sparse_forward.__get__(sparse_mlp, type(sparse_mlp))
                sparse_mlp.last_selected_experts = None
                sparse_mlp.last_activation_frequency = None
                sparse_mlp.last_load_balance_loss = None
                sparse_mlp.last_routing_weights = None
                self.sparse_layers.append((layer_id, sparse_mlp))
        if len(self.sparse_layers) != TEXT_SWITCH_NUM_SPARSE_LAYERS:
            raise RuntimeError(
                "Expected exactly "
                f"{TEXT_SWITCH_NUM_SPARSE_LAYERS} sparse encoder layers, "
                f"found {len(self.sparse_layers)}."
            )

    def forward(self, input_ids, attention_mask):
        for _, sparse_mlp in self.sparse_layers:
            sparse_mlp._active_attention_mask = attention_mask
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = encoded.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        logits = self.classifier(self.dropout(pooled))
        return logits

    def expert_statistics(self):
        frequencies = []
        losses = []
        for _, sparse_mlp in self.sparse_layers:
            frequencies.append(sparse_mlp.last_activation_frequency)
            losses.append(sparse_mlp.last_load_balance_loss)
        return frequencies, losses

    def named_expert_parameter_groups(self):
        groups = {}
        for name, param in self.named_parameters():
            if ".mlp.experts.expert_" in name:
                marker = name.split(".mlp.experts.expert_", 1)[1]
                expert_id = int(marker.split(".", 1)[0])
                layer_id = int(name.split(".block.", 1)[1].split(".", 1)[0])
                groups[(layer_id, expert_id)] = groups.get((layer_id, expert_id), [])
                groups[(layer_id, expert_id)].append((name, param))
        return groups
