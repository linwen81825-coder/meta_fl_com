import torch
import torch.nn as nn

from FedAvg_LN_s_text_switch import (
    average_weight_updates,
    client_train,
    get_routed_sample_counts,
)


class _FakeSparseLayer:
    def __init__(self):
        self.last_selected_experts = None
        self.last_load_balance_loss = None


class _TinySwitchLikeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.sparse_layers = [(0, _FakeSparseLayer())]

    def forward(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.shape
        selected = torch.zeros(
            batch_size, seq_len, 2, dtype=torch.long, device=input_ids.device
        )
        selected[..., 1] = 1
        self.sparse_layers[0][1].last_selected_experts = selected
        self.sparse_layers[0][1].last_load_balance_loss = self.scale.square() * 0.0

        features = (
            input_ids.float() * attention_mask.float()
        ).sum(dim=1) / attention_mask.sum(dim=1).clamp_min(1)
        score = self.scale * features
        return torch.stack((score, -score), dim=1)


def test_routed_sample_counts_ignore_padding_and_count_each_example_once():
    sparse = _FakeSparseLayer()
    sparse.last_selected_experts = torch.tensor(
        [
            [[0, 1], [1, 2], [2, 3]],
            [[0, 2], [1, 3], [2, 3]],
        ]
    )
    model = nn.Module()
    model.sparse_layers = [(4, sparse)]
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])

    layer_ids, counts = get_routed_sample_counts(model, mask, num_experts=4)

    assert layer_ids == [4]
    assert torch.equal(counts[0], torch.tensor([2.0, 1.0, 2.0, 0.0]))


def test_fedavg_client_training_executes_local_sgd_step():
    torch.manual_seed(649)
    model = _TinySwitchLikeModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.2)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3], [3, 2, 1], [2, 4, 1], [4, 1, 2]]),
        "attention_mask": torch.ones(4, 3, dtype=torch.long),
        "label": torch.tensor([0, 1, 0, 1]),
    }
    before = model.scale.detach().clone()
    global_state_cpu = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }

    loss, updates = client_train(
        model=model,
        train_loader=[batch],
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=1,
        num_batches=1,
        global_state_cpu=global_state_cpu,
        load_balance_coef=0.0,
        device=torch.device("cpu"),
        num_experts=4,
    )

    assert loss > 0
    assert not torch.equal(model.scale.detach(), before)
    assert torch.allclose(
        updates["scale"],
        model.scale.detach().cpu() - before.cpu(),
    )
    assert optimizer.state, "SGD momentum state should be created by optimizer.step()."


def test_fedavg_aggregation_is_equal_client_average():
    reference = {
        "weight": torch.tensor([10.0, -2.0]),
        "integer_buffer": torch.tensor(3, dtype=torch.long),
    }
    update_sums = {
        "weight": torch.tensor([6.0, 12.0]),
        "integer_buffer": torch.tensor(5.0),
    }

    averaged = average_weight_updates(
        update_sums, reference_state=reference, num_clients=3
    )

    assert torch.allclose(averaged["weight"], torch.tensor([2.0, 4.0]))
    assert averaged["integer_buffer"].item() == 2
