import torch
import torch.nn as nn

from model.transformer_moe_head import MetaTransformerMoEHeadClassifier


class TinyWeightNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


def test_cnn_faithful_transformer_keeps_meta_gradient_path():
    torch.manual_seed(649)
    model = MetaTransformerMoEHeadClassifier(
        vocab_size=64,
        num_classes=4,
        max_length=8,
        hidden_dim=16,
        num_heads=4,
        ffn_dim=32,
        num_layers=2,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=12,
        dropout=0.0,
    )
    model.train()
    input_ids = torch.randint(0, 64, (6, 8))
    attention_mask = torch.ones_like(input_ids)
    labels = torch.randint(0, 4, (6,))
    criterion = nn.CrossEntropyLoss()

    logits = model(input_ids, attention_mask)
    selected = model.fc.last_selected_experts
    assert selected.shape == (6, 2)
    counts = torch.bincount(selected.reshape(-1), minlength=4).float()
    assert torch.isclose((counts / 6.0).sum(), torch.tensor(2.0))

    params = list(model.named_params(model))
    grads = torch.autograd.grad(
        criterion(logits, labels) + 0.01 * model.last_load_balance_loss,
        tuple(param for _, param in params),
        allow_unused=True,
    )

    # The original CNN rule normalizes each expert gradient by B / routed_count.
    normalized = []
    for (name, param), grad in zip(params, grads):
        if grad is None:
            grad = torch.zeros_like(param)
        if name.startswith("fc.experts."):
            expert_id = int(name.split(".")[2])
            grad = grad * (6.0 / counts[expert_id]) if counts[expert_id] else torch.zeros_like(grad)
        normalized.append(grad.detach())

    meta_net = TinyWeightNet()
    frequencies = counts.unsqueeze(0).expand(3, -1) / 6.0
    losses = torch.tensor([0.2, 0.5, 0.8]).view(3, 1)
    losses = (losses - losses.mean()) / losses.std(unbiased=False).clamp_min(1e-12)
    features = torch.stack([losses.expand(-1, 4), frequencies], dim=-1)
    raw = meta_net(features.reshape(-1, 2)).view(3, 4)
    weights = raw / raw.sum(dim=0, keepdim=True)

    pseudo = MetaTransformerMoEHeadClassifier(
        vocab_size=64, num_classes=4, max_length=8,
        hidden_dim=16, num_heads=4, ffn_dim=32,
        num_layers=2, num_experts=4, top_k=2,
        expert_hidden_dim=12, dropout=0.0,
    )
    pseudo.load_state_dict(model.state_dict())
    aggregated = []
    for index, (name, param) in enumerate(pseudo.named_params(pseudo)):
        if name.startswith("fc.experts."):
            expert_id = int(name.split(".")[2])
            client_weights = weights[:, expert_id]
        else:
            client_weights = torch.full((3,), 1.0 / 3.0)
        # Use client-dependent gradients so the meta loss has a nonzero
        # derivative with respect to the normalized client weights.
        client_gradients = torch.stack(
            [normalized[index], normalized[index] * 1.7, normalized[index] * 0.4],
            dim=0,
        )
        aggregated.append(
            (client_gradients * client_weights.view(3, *([1] * normalized[index].dim()))).sum(dim=0)
        )

    pseudo.update_params(lr_inner=0.01, source_params=aggregated)
    meta_logits = pseudo(input_ids, attention_mask)
    meta_loss = criterion(meta_logits, labels)
    meta_loss.backward()

    assert any(
        parameter.grad is not None and parameter.grad.abs().sum().item() > 0
        for parameter in meta_net.parameters()
    )
