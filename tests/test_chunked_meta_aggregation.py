import torch

from model.chunked_meta_aggregation import aggregate_client_gradients_cpu


def _reference_aggregate(
    named_params,
    client_grads,
    sample_counts,
    expert_weights,
    fedavg_weight,
    expert_locations,
    sparse_block_ids,
    batch_size,
    learning_rate,
):
    sparse_index_by_block = {
        block_id: index for index, block_id in enumerate(sparse_block_ids)
    }
    aggregated = {}
    for parameter_index, (name, parameter) in enumerate(named_params.items()):
        location = expert_locations.get(name)
        if location is None:
            weight_vector = fedavg_weight
            sparse_index = expert_id = None
        else:
            layer_id, expert_id = location
            sparse_index = sparse_index_by_block[layer_id]
            weight_vector = expert_weights[:, sparse_index, expert_id]

        grad_sum = torch.zeros_like(parameter)
        for client_id in range(len(client_grads)):
            grad = client_grads[client_id][parameter_index]
            if location is not None:
                count = sample_counts[client_id, sparse_index, expert_id]
                if count.item() > 0:
                    grad = grad * (batch_size / count)
                else:
                    grad = torch.zeros_like(grad)
            grad_sum = grad_sum + weight_vector[client_id] * grad
        aggregated[name] = parameter - learning_rate * grad_sum
    return aggregated


def _meta_objective(aggregated):
    return sum((value.square().sum() for value in aggregated.values()))


def test_cpu_chunked_aggregation_matches_original_values_and_metanet_gradient():
    torch.manual_seed(649)
    num_clients = 13
    named_params = {
        "dense.weight": torch.randn(3, 2, requires_grad=True),
        "encoder.block.3.layer.1.mlp.experts.expert_1.wi.weight": torch.randn(
            2, 3, requires_grad=True
        ),
    }
    client_grads = [
        (
            torch.randn_like(named_params["dense.weight"]),
            torch.randn_like(
                named_params[
                    "encoder.block.3.layer.1.mlp.experts.expert_1.wi.weight"
                ]
            ),
        )
        for _ in range(num_clients)
    ]
    sample_counts = torch.tensor(
        [
            [[1.0, float((client_id % 4) * 2)]]
            for client_id in range(num_clients)
        ]
    )
    fedavg_weight = torch.full((num_clients,), 1.0 / num_clients)

    raw_weights_reference = torch.randn(
        num_clients, 1, 2, requires_grad=True
    )
    expert_weights_reference = torch.softmax(raw_weights_reference, dim=0)
    reference = _reference_aggregate(
        named_params=named_params,
        client_grads=client_grads,
        sample_counts=sample_counts,
        expert_weights=expert_weights_reference,
        fedavg_weight=fedavg_weight,
        expert_locations={
            "dense.weight": None,
            "encoder.block.3.layer.1.mlp.experts.expert_1.wi.weight": (3, 1),
        },
        sparse_block_ids=[3],
        batch_size=4,
        learning_rate=0.025,
    )
    reference_loss = _meta_objective(reference)
    reference_meta_grad = torch.autograd.grad(
        reference_loss, raw_weights_reference
    )[0]

    raw_weights_chunked = raw_weights_reference.detach().clone().requires_grad_(True)
    expert_weights_chunked = torch.softmax(raw_weights_chunked, dim=0)
    chunked = aggregate_client_gradients_cpu(
        named_params=named_params,
        client_grads_cpu=client_grads,
        sample_counts_cpu=sample_counts,
        expert_weights=expert_weights_chunked,
        fedavg_weight=fedavg_weight,
        expert_locations={
            "dense.weight": None,
            "encoder.block.3.layer.1.mlp.experts.expert_1.wi.weight": (3, 1),
        },
        sparse_block_ids=[3],
        batch_size=4,
        learning_rate=0.025,
        gradient_chunk_size=10,
    )
    chunked_loss = _meta_objective(chunked)
    chunked_meta_grad = torch.autograd.grad(
        chunked_loss, raw_weights_chunked
    )[0]

    for name in named_params:
        torch.testing.assert_close(
            chunked[name], reference[name], rtol=1e-6, atol=1e-7
        )
    torch.testing.assert_close(
        chunked_meta_grad, reference_meta_grad, rtol=1e-6, atol=1e-7
    )


def test_chunk_size_one_and_uneven_final_chunk_are_supported():
    torch.manual_seed(17)
    named_params = {"dense.weight": torch.randn(2, 2, requires_grad=True)}
    client_grads = [
        (torch.randn(2, 2),)
        for _ in range(11)
    ]
    sample_counts = torch.zeros(11, 1, 1)
    raw_weights = torch.randn(11, 1, 1, requires_grad=True)
    expert_weights = torch.softmax(raw_weights, dim=0)
    fedavg_weight = torch.full((11,), 1.0 / 11)

    aggregated = aggregate_client_gradients_cpu(
        named_params=named_params,
        client_grads_cpu=client_grads,
        sample_counts_cpu=sample_counts,
        expert_weights=expert_weights,
        fedavg_weight=fedavg_weight,
        expert_locations={"dense.weight": None},
        sparse_block_ids=[3],
        batch_size=4,
        learning_rate=0.01,
        gradient_chunk_size=10,
    )
    assert aggregated["dense.weight"].shape == (2, 2)
    assert torch.isfinite(aggregated["dense.weight"]).all()
