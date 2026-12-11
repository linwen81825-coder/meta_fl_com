"""Standard FedAvg for the Top-2 Switch Transformer text experiments.

This is the independent FedAvg baseline for Meta_LN_s_z_lb_text_switch.py.
It reuses the exact same text splitter and model class, but uses the original
FedAvg client update protocol from commit 2db7e24748bfcb48c368fa651a09a3d54ecea3d3:
one local SGD batch per client per round, optimizer.step(), persistent
per-client momentum state, and equal averaging of complete client model deltas.

The only model-specific adaptation is counting how many client examples route
to each expert in each sparse layer, excluding padding tokens.
"""
import argparse
import copy
import math
import os
import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from dataset.dataSplit_text_switch import get_text_data_loaders
from model.switch_transformer_top2 import SwitchTop2TextClassifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch, device):
    return (
        batch["input_ids"].to(device, non_blocking=True),
        batch["attention_mask"].to(device, non_blocking=True),
        batch["label"].to(device=device, dtype=torch.long, non_blocking=True),
    )


def autocast_context(device, enabled):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def get_expert_location(name):
    marker = ".mlp.experts.expert_"
    if marker not in name:
        return None
    tail = name.split(marker, 1)[1]
    expert_id = int(tail.split(".", 1)[0])
    layer_id = int(name.split(".block.", 1)[1].split(".", 1)[0])
    return layer_id, expert_id


def optimizer_state_to_cpu(obj):
    """Recursively keep each client's SGD momentum state on CPU."""
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {key: optimizer_state_to_cpu(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [optimizer_state_to_cpu(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(optimizer_state_to_cpu(value) for value in obj)
    return copy.deepcopy(obj)


def get_routed_sample_counts(model, attention_mask, num_experts):
    """Return counts[layer_index, expert_id] of examples routed to an expert."""
    valid_tokens = attention_mask.to(dtype=torch.bool)
    layer_counts = []
    layer_ids = []

    for layer_id, sparse_mlp in model.sparse_layers:
        selected = sparse_mlp.last_selected_experts
        if selected is None:
            raise RuntimeError(
                f"Switch sparse layer {layer_id} did not record Top-2 selections."
            )
        if selected.ndim != 3 or selected.shape[-1] != 2:
            raise RuntimeError(
                "Expected last_selected_experts with shape [batch, seq_len, 2]."
            )
        if selected.shape[:2] != valid_tokens.shape:
            raise RuntimeError("Routing selections and attention mask have different shapes.")

        counts = []
        for expert_id in range(num_experts):
            # A client example counts once for an expert even if that expert
            # receives several of its valid tokens.
            routed_tokens = (selected == expert_id).any(dim=-1) & valid_tokens
            routed_examples = routed_tokens.any(dim=1)
            counts.append(routed_examples.sum().to(dtype=torch.float32))
        layer_counts.append(torch.stack(counts))
        layer_ids.append(layer_id)

    if not layer_counts:
        raise RuntimeError("The Switch model has no sparse encoder layers.")
    return layer_ids, torch.stack(layer_counts)


def client_train(
    model,
    train_loader,
    criterion,
    optimizer,
    num_epochs,
    num_batches,
    global_state_cpu,
    load_balance_coef,
    device,
    num_experts=4,
    amp_enabled=False,
):
    """Run the original FedAvg local SGD update for one client."""
    model.train()
    train_loss = 0.0
    trained_batches = 0

    sparse_layer_ids = [layer_id for layer_id, _ in model.sparse_layers]
    sparse_layer_to_index = {
        layer_id: index for index, layer_id in enumerate(sparse_layer_ids)
    }

    for _ in range(num_epochs):
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= num_batches:
                break

            input_ids, attention_mask, labels = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)

            with autocast_context(device, amp_enabled):
                logits = model(input_ids, attention_mask)
            cross_entropy_loss = criterion(logits.float(), labels)

            balance_losses = [
                sparse_mlp.last_load_balance_loss
                for _, sparse_mlp in model.sparse_layers
            ]
            if any(loss is None for loss in balance_losses):
                raise RuntimeError("A sparse layer did not report its load-balance loss.")
            load_balance_loss = torch.stack(balance_losses).mean()
            training_loss = (
                cross_entropy_loss + load_balance_coef * load_balance_loss
            )
            training_loss.backward()

            layer_ids, routed_sample_counts = get_routed_sample_counts(
                model, attention_mask, num_experts
            )
            layer_to_index = {
                layer_id: index for index, layer_id in enumerate(layer_ids)
            }
            batch_sample_count = float(labels.size(0))

            # Match the source FedAvg implementation's expert-gradient
            # normalization, adapted from image examples to text examples.
            for param_name, param in model.named_parameters():
                location = get_expert_location(param_name)
                if location is None or param.grad is None:
                    continue

                layer_id, expert_id = location
                if layer_id not in layer_to_index:
                    raise RuntimeError(
                        f"Expert parameter refers to non-sparse layer {layer_id}."
                    )
                sparse_index = layer_to_index[layer_id]
                routed_count = routed_sample_counts[sparse_index, expert_id]

                if routed_count.item() > 0:
                    param.grad.mul_(batch_sample_count / routed_count)
                else:
                    param.grad.zero_()

            # This is the defining local optimizer update of the FedAvg baseline.
            optimizer.step()

            train_loss += cross_entropy_loss.item()
            trained_batches += 1

    if trained_batches == 0:
        raise RuntimeError("Client train loader produced no batch.")

    weight_updates = {}
    for name, value in model.state_dict().items():
        weight_updates[name] = (
            value.detach().cpu() - global_state_cpu[name]
        )

    return train_loss / trained_batches, weight_updates


def accumulate_weight_updates(update_sums, weight_updates):
    """Accumulate client model deltas without retaining all client copies."""
    for name, update in weight_updates.items():
        if update.is_floating_point() or update.is_complex():
            if name not in update_sums:
                update_sums[name] = torch.zeros_like(update)
            update_sums[name].add_(update)
        else:
            if name not in update_sums:
                update_sums[name] = torch.zeros_like(update, dtype=torch.float32)
            update_sums[name].add_(update.float())


def average_weight_updates(update_sums, reference_state, num_clients):
    """Standard equal-client FedAvg over complete local model deltas."""
    averaged = {}
    for name, update_sum in update_sums.items():
        reference = reference_state[name]
        if reference.is_floating_point() or reference.is_complex():
            delta = (update_sum / num_clients).to(reference.dtype)
        else:
            delta = (update_sum / num_clients).round().to(reference.dtype)
        averaged[name] = delta
    return averaged


def update_model(model, averaged_updates):
    state = model.state_dict()
    with torch.no_grad():
        for name, value in state.items():
            delta = averaged_updates[name].to(
                device=value.device, dtype=value.dtype
            )
            value.add_(delta)


def evaluate(model, loader, criterion, device, amp_enabled=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask, labels = move_batch(batch, device)
            with autocast_context(device, amp_enabled):
                logits = model(input_ids, attention_mask)
            loss = criterion(logits.float(), labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(
        description="FedAvg baseline with a Top-2 Switch Transformer text classifier."
    )
    parser.add_argument(
        "--dataset",
        choices=["yelp_review_full", "ag_news", "dbpedia_14"],
        default="yelp_review_full",
    )
    parser.add_argument(
        "--initialization",
        choices=["scratch"],
        default="scratch",
    )
    parser.add_argument(
        "--tokenizer_name", "--model_name", dest="tokenizer_name",
        default="google/switch-base-8",
        help="Tokenizer source only; no pretrained model weights/config are loaded.",
    )
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--num_rounds", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--meta_batch_size", type=int, default=32)
    parser.add_argument("--metadata_size", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--tokenize_batch_size", type=int, default=1024)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--d_ff", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--local_batches", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--min_lr", type=float, default=0.001)
    # These are the values used by the source FedAvg code at the baseline commit.
    parser.add_argument("--momentum", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--nesterov", type=str, default="false")
    parser.add_argument("--load_balance_coef", type=float, default=0.0)
    parser.add_argument("--persist_client_momentum", type=str, default="true")
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--use_dirichlet", type=str, default="true")
    parser.add_argument("--label_noise", type=str, default="true")
    parser.add_argument("--seed", type=int, default=649)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", type=str, default="true")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--save_dir", default="./save_text_switch_scratch/fedavg")
    parser.add_argument("--save_every", type=int, default=50)
    args = parser.parse_args()

    if args.top_k != 2 or args.num_experts != 4:
        raise ValueError("This experiment fixes num_experts=4 and top_k=2.")
    if args.local_batches != 1:
        raise ValueError("The source FedAvg protocol uses exactly one local batch per round.")
    if args.momentum < 0:
        raise ValueError("--momentum must be non-negative.")
    if args.eval_every <= 0:
        raise ValueError("--eval_every must be a positive integer.")
    if args.tokenize_batch_size <= 0:
        raise ValueError("--tokenize_batch_size must be a positive integer.")

    use_dirichlet = args.use_dirichlet.lower() == "true"
    use_label_noise = args.label_noise.lower() == "true"
    persist_client_momentum = args.persist_client_momentum.lower() == "true"
    nesterov = args.nesterov.lower() == "true"

    set_seed(args.seed)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(args.device)
    else:
        device = torch.device("cpu")
    amp_enabled = (
        args.amp.lower() == "true"
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    os.makedirs(args.save_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name, cache_dir=args.cache_dir
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer must provide a pad_token_id or eos_token.")
        tokenizer.pad_token = tokenizer.eos_token

    # Calling the same splitter with the same seed gives Meta-FL and FedAvg
    # identical metadata reservation, client indices, Dirichlet allocation,
    # per-client noise rates/noisy labels, and clean test set.
    client_loaders, test_loader, _ = get_text_data_loaders(
        dataset_name=args.dataset,
        tokenizer=tokenizer,
        num_clients=args.num_clients,
        batch_size=args.batch_size,
        meta_batch_size=args.meta_batch_size,
        metadata_size=args.metadata_size,
        max_length=args.max_length,
        use_dirichlet=use_dirichlet,
        dirichlet_alpha=args.dirichlet_alpha,
        isnoise=use_label_noise,
        seed=args.seed,
        cache_dir=args.cache_dir,
        data_dir=args.data_dir,
        tokenize_batch_size=args.tokenize_batch_size,
    )

    num_classes = {
        "yelp_review_full": 5,
        "ag_news": 4,
        "dbpedia_14": 14,
    }[args.dataset]
    model = SwitchTop2TextClassifier(
        num_classes=num_classes,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
        num_experts=args.num_experts,
        num_layers=args.num_layers,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    criterion = nn.CrossEntropyLoss()

    if len(model.sparse_layers) == 0:
        raise RuntimeError("No sparse Switch Transformer layers were constructed.")

    # Keep one model on the GPU: reload the global state before each client,
    # train locally, then restore the global state before applying FedAvg.
    client_optimizer_states = [None for _ in range(args.num_clients)]
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    estimated_momentum_gib = (
        parameter_bytes * args.num_clients / (1024 ** 3)
        if persist_client_momentum and args.momentum > 0
        else 0.0
    )

    print("EXPERIMENT_CONFIG_BEGIN")
    print("method=standard_fedavg")
    print(f"dataset={args.dataset}")
    print("initialization=scratch")
    print(f"tokenizer_source={args.tokenizer_name}")
    print(f"device={device}; amp_bf16={amp_enabled}")
    print(f"num_clients={args.num_clients}; clients_per_round={args.num_clients}")
    print(f"num_rounds={args.num_rounds}; batch_size={args.batch_size}")
    print(f"local_batches={args.local_batches}; local_epochs=1")
    print(
        f"metadata_size={args.metadata_size}; max_length={args.max_length}; "
        f"eval_every={args.eval_every}"
    )
    print(f"use_dirichlet={use_dirichlet}; dirichlet_alpha={args.dirichlet_alpha}")
    print(f"random_per_client_label_noise={use_label_noise}")
    model_config = model.model_config
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    expert_groups = model.named_expert_parameter_groups()
    expert_parameters = sum(
        parameter.numel()
        for group in expert_groups.values()
        for _, parameter in group
    )
    print(
        "model_architecture="
        f"encoder_layers={model_config.num_layers}; "
        f"sparse_encoder_layers={model_config.num_sparse_encoder_layers}; "
        f"d_model={model_config.d_model}; d_ff={model_config.d_ff}; "
        f"num_heads={model_config.num_heads}; total_params={total_parameters:,}; "
        f"expert_params={expert_parameters:,}; independent_expert_classifiers=4"
    )
    print(f"num_experts={args.num_experts}; top_k={args.top_k}; sparse_layers={len(model.sparse_layers)}")
    print("client_optimizer=SGD")
    print(f"momentum={args.momentum}; weight_decay={args.weight_decay}; nesterov={nesterov}")
    print(f"lr_max={args.lr}; lr_min={args.min_lr}; lr_scheduler=cosine")
    print(f"load_balance_coef={args.load_balance_coef}")
    print("expert_gradient_normalization=client_examples_routed_to_expert")
    print("aggregation=equal_average_full_client_model_deltas")
    print("local_update=optimizer.step")
    print(f"persist_client_momentum={persist_client_momentum}")
    print(f"estimated_client_momentum_storage_gib={estimated_momentum_gib:.2f}")
    print("client_loader_seed_rule=seed+1000+(client_id+1)")
    print("EXPERIMENT_CONFIG_END", flush=True)

    if estimated_momentum_gib > 32:
        print(
            "WARNING: Persistent per-client SGD momentum may require substantial host RAM. "
            "Set --persist_client_momentum false only if you accept resetting each "
            "client's momentum every round.",
            flush=True,
        )

    best_acc = 0.0
    for round_idx in range(args.num_rounds):
        current_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (
            1.0 + math.cos(math.pi * round_idx / args.num_rounds)
        )

        # Clone the round-start global state; it must not change during local training.
        global_state_gpu = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        global_state_cpu = {
            name: value.detach().cpu().clone()
            for name, value in global_state_gpu.items()
        }

        client_losses = []
        update_sums = {}

        for client_id, train_loader in enumerate(client_loaders):
            model.load_state_dict(global_state_gpu, strict=True)

            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=current_lr,
                momentum=args.momentum,
                nesterov=nesterov,
                weight_decay=args.weight_decay,
            )

            if persist_client_momentum and client_optimizer_states[client_id] is not None:
                optimizer.load_state_dict(client_optimizer_states[client_id])
                for group in optimizer.param_groups:
                    group["lr"] = current_lr

            train_loss, weight_updates = client_train(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                num_epochs=1,
                num_batches=args.local_batches,
                global_state_cpu=global_state_cpu,
                load_balance_coef=args.load_balance_coef,
                device=device,
                num_experts=args.num_experts,
                amp_enabled=amp_enabled,
            )
            client_losses.append(train_loss)
            accumulate_weight_updates(update_sums, weight_updates)

            if persist_client_momentum:
                client_optimizer_states[client_id] = optimizer_state_to_cpu(
                    optimizer.state_dict()
                )

            del optimizer
            del weight_updates

        averaged_updates = average_weight_updates(
            update_sums,
            global_state_cpu,
            args.num_clients,
        )

        # Discard the final client's local model and apply the equal FedAvg delta
        # to the common round-start global model.
        model.load_state_dict(global_state_gpu, strict=True)
        update_model(model, averaged_updates)

        should_evaluate = (
            (round_idx + 1) % args.eval_every == 0
            or round_idx + 1 == args.num_rounds
        )
        if should_evaluate:
            test_loss, test_acc = evaluate(
                model, test_loader, criterion, device, amp_enabled=amp_enabled
            )
            best_acc = max(best_acc, test_acc)
            evaluation_text = (
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
                f"Best Acc: {best_acc:.2f}%"
            )
        else:
            evaluation_text = f"Test: skipped (eval_every={args.eval_every}) | Best Acc: {best_acc:.2f}%"
        mean_client_loss = sum(client_losses) / max(len(client_losses), 1)

        print(
            f"Round {round_idx + 1} | Client Loss: {mean_client_loss:.4f} | "
            f"{evaluation_text}",
            flush=True,
        )

        if args.save_every > 0 and (
            (round_idx + 1) % args.save_every == 0 or round_idx == 0
        ):
            torch.save(
                {
                    "round": round_idx + 1,
                    "model": model.state_dict(),
                    "args": vars(args),
                    "best_acc": best_acc,
                },
                os.path.join(
                    args.save_dir, f"checkpoint_round_{round_idx + 1}.pt"
                ),
            )


if __name__ == "__main__":
    main()
