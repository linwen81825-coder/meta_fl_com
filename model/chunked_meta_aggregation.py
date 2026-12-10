"""CPU-offloaded, chunked client-gradient aggregation for Meta-FL.

Client gradients are computed in GPU chunks, copied to CPU, and aggregated
there. The aggregation remains differentiable with respect to MetaNet weights:
expert weights are copied to CPU with their autograd history intact, and the
aggregated parameters are copied back to the model device before Meta Loss.
"""
import torch


def aggregate_client_gradients_cpu(
    named_params,
    client_grads_cpu,
    sample_counts_cpu,
    expert_weights,
    fedavg_weight,
    expert_locations,
    sparse_block_ids,
    batch_size,
    learning_rate,
    gradient_chunk_size=10,
):
    """Aggregate detached client gradients on CPU while preserving MetaNet grads.

    Args:
        named_params: Ordered mapping of model parameter names to parameters.
        client_grads_cpu: Per-client tuples of detached CPU gradients. Tuple
            order must match named_params.
        sample_counts_cpu: [num_clients, num_sparse_layers, num_experts].
        expert_weights: Differentiable [num_clients, num_sparse_layers,
            num_experts] tensor produced by MetaNet; may live on GPU.
        fedavg_weight: [num_clients] equal-client weights.
        expert_locations: Mapping parameter name -> (encoder_block_id,
            expert_id), or None for non-expert parameters.
        sparse_block_ids: Encoder block IDs in the same order as the
            sparse-layer dimension of expert_weights/sample_counts_cpu.
        batch_size: Original client batch size used by the routed-sample
            correction.
        learning_rate: Current round learning rate.
        gradient_chunk_size: Number of clients accumulated per CPU chunk.

    Returns:
        Ordered mapping of parameter names to aggregated tensors on each
        parameter's original device. The path from Meta Loss to expert_weights
        remains differentiable through the CPU aggregation.
    """
    num_clients = len(client_grads_cpu)
    if num_clients == 0:
        raise ValueError("client_grads_cpu must contain at least one client.")
    if gradient_chunk_size <= 0:
        raise ValueError("gradient_chunk_size must be positive.")
    if sample_counts_cpu.shape[0] != num_clients:
        raise ValueError(
            "sample_counts_cpu client dimension does not match gradients."
        )
    if expert_weights.shape[0] != num_clients:
        raise ValueError(
            "expert_weights client dimension does not match gradients."
        )

    # Tensor.to("cpu") is differentiable. Do not detach expert_weights here:
    # Meta Loss must propagate through this copy back to the MetaNet.
    expert_weights_cpu = expert_weights.to(device="cpu")
    fedavg_weight_cpu = fedavg_weight.to(device="cpu")
    sample_counts_cpu = sample_counts_cpu.detach().to(device="cpu")

    sparse_index_by_block = {
        block_id: index for index, block_id in enumerate(sparse_block_ids)
    }
    routed_scales = torch.where(
        sample_counts_cpu > 0,
        float(batch_size) / sample_counts_cpu.clamp_min(1.0),
        torch.zeros_like(sample_counts_cpu),
    )

    aggregated = {}
    for parameter_index, (name, parameter) in enumerate(named_params.items()):
        location = expert_locations.get(name)
        if location is None:
            weight_vector = fedavg_weight_cpu
            sparse_index = None
            expert_id = None
        else:
            layer_id, expert_id = location
            if layer_id not in sparse_index_by_block:
                raise KeyError(
                    f"Expert parameter {name} refers to unknown sparse layer {layer_id}."
                )
            sparse_index = sparse_index_by_block[layer_id]
            weight_vector = expert_weights_cpu[:, sparse_index, expert_id]

        grad_sum = torch.zeros(
            parameter.shape, dtype=parameter.dtype, device="cpu"
        )
        for chunk_start in range(0, num_clients, gradient_chunk_size):
            chunk_end = min(chunk_start + gradient_chunk_size, num_clients)
            chunk_sum = torch.zeros_like(grad_sum)
            for client_id in range(chunk_start, chunk_end):
                grad = client_grads_cpu[client_id][parameter_index]
                if grad.device.type != "cpu":
                    raise ValueError(
                        "All client gradients must be offloaded to CPU before aggregation."
                    )
                if location is not None:
                    scale = routed_scales[client_id, sparse_index, expert_id]
                    grad = grad * scale.to(dtype=grad.dtype)
                chunk_sum = chunk_sum + weight_vector[client_id].to(
                    dtype=grad.dtype
                ) * grad
            grad_sum = grad_sum + chunk_sum

        # Keep the identity path from aggregated parameters to the round-start
        # model parameters, matching the original functional update expression.
        parameter_cpu = parameter.to(device="cpu")
        aggregated_cpu = parameter_cpu - learning_rate * grad_sum
        aggregated[name] = aggregated_cpu.to(
            device=parameter.device, dtype=parameter.dtype
        )

    return aggregated
