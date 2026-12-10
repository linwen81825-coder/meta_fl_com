import torch
from transformers import SwitchTransformersConfig, SwitchTransformersEncoderModel
from transformers.models.switch_transformers.modeling_switch_transformers import SwitchTransformersSparseMLP

from model.switch_transformer_top2 import (
    TEXT_SWITCH_NUM_LAYERS,
    TEXT_SWITCH_NUM_SPARSE_LAYERS,
    _top2_sparse_forward,
    configure_shared_switch_config,
)


def test_switch_sparse_mlp_top2_routes_and_backpropagates():
    config = SwitchTransformersConfig(
        vocab_size=64,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_heads=4,
        num_layers=2,
        num_decoder_layers=2,
        num_experts=4,
        expert_capacity=128,
        router_bias=False,
        router_jitter_noise=0.0,
        router_ignore_padding_tokens=True,
    )
    mlp = SwitchTransformersSparseMLP(config)
    mlp.forward = _top2_sparse_forward.__get__(mlp, type(mlp))
    mlp._active_attention_mask = torch.tensor(
        [[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long
    )
    hidden = torch.randn(2, 4, 16, requires_grad=True)
    output = mlp(hidden)

    assert output.shape == hidden.shape
    assert mlp.last_selected_experts.shape == (2, 4, 2)
    assert torch.all(mlp.last_activation_frequency >= 0)
    assert torch.allclose(
        mlp.last_activation_frequency.sum(),
        torch.tensor(2.0),
        atol=1e-5,
    )
    output.square().mean().backward()
    assert hidden.grad is not None
    expert_grads = [
        expert.wi.weight.grad
        for expert in mlp.experts.values()
        if expert.wi.weight.grad is not None
    ]
    assert expert_grads, "At least one selected expert must receive gradients."
    assert mlp.router.classifier.weight.grad is not None


def test_pretrained_and_scratch_share_the_same_lightweight_switch_architecture():
    # Start from the public checkpoint's encoder dimensions/depth and apply
    # the shared architecture transformation used by both init paths.
    config = SwitchTransformersConfig(
        vocab_size=64,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_heads=4,
        num_layers=12,
        num_sparse_encoder_layers=6,
        num_decoder_layers=12,
        num_sparse_decoder_layers=6,
        num_experts=8,
        expert_capacity=128,
        router_jitter_noise=0.0,
        router_ignore_padding_tokens=True,
    )
    config = configure_shared_switch_config(config, num_experts=4)
    encoder = SwitchTransformersEncoderModel(config)

    sparse_ids = [
        index
        for index, block in enumerate(encoder.encoder.block)
        if getattr(block.layer[-1], "is_sparse", False)
    ]
    assert len(encoder.encoder.block) == TEXT_SWITCH_NUM_LAYERS == 4
    assert config.num_sparse_encoder_layers == TEXT_SWITCH_NUM_SPARSE_LAYERS == 2
    assert config.encoder_sparse_step == 2
    assert config.num_experts == 4
    assert config.d_model == 16
    assert config.d_ff == 32
    assert config.num_heads == 4
    assert sparse_ids == [1, 3]
