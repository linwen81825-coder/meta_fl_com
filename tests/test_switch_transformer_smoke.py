import torch

from model.switch_transformer import Top2MoETransformer


def test_top2_moe_transformer_forward_and_gradients():
    torch.manual_seed(7)
    model = Top2MoETransformer(
        vocab_size=128,
        num_classes=4,
        max_length=16,
        hidden_dim=32,
        num_heads=4,
        ffn_dim=64,
        num_layers=2,
        num_experts=4,
        top_k=2,
        dropout=0.0,
    )

    input_ids = torch.randint(0, 128, (3, 10))
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    labels = torch.tensor([0, 1, 3], dtype=torch.long)

    logits = model(input_ids, attention_mask)
    assert logits.shape == (3, 4)
    assert len(model.last_expert_counts) == 2
    assert len(model.last_expert_frequencies) == 2

    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss = loss + 0.01 * model.last_load_balance_loss
    gradients = torch.autograd.grad(
        loss,
        tuple(model.params()),
        allow_unused=True,
    )

    assert len(gradients) == len(tuple(model.params()))
    assert any(gradient is not None for gradient in gradients)

    for layer_counts, valid_count in zip(
        model.last_expert_counts,
        model.last_valid_token_counts,
    ):
        assert int(layer_counts.sum().item()) == valid_count * 2
