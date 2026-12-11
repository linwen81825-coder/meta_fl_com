"""Faithful Meta-FL training with a Switch-Transformer Top-2 text backbone.

The round/client/meta update order follows Meta_LN_s_z_lb_cnn.py at
2db7e24748bfcb48c368fa651a09a3d54ecea3d3. Only model-specific adaptations:
text batches, token-level Top-2 routing statistics, and functional updates
for standard Hugging Face nn.Parameter tensors.
"""
import argparse
import math
import os
import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call
from transformers import AutoTokenizer

from dataset.dataSplit_text_switch import get_text_data_loaders
from model.model import MLP
from model.switch_transformer_top2 import SwitchTop2TextClassifier
from model.chunked_meta_aggregation import aggregate_client_gradients_cpu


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
        batch["label"].to(device, dtype=torch.long, non_blocking=True),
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


def get_available_host_ram_gib():
    try:
        available_bytes = (
            os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        )
        return available_bytes / (1024 ** 3)
    except (AttributeError, OSError, ValueError, KeyError):
        return None


def evaluate(model, loader, criterion, device, amp_enabled=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids, mask, labels = move_batch(batch, device)
            with autocast_context(device, amp_enabled):
                logits = model(input_ids, mask)
            loss = criterion(logits.float(), labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(-1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["yelp_review_full", "ag_news", "dbpedia_14"], default="yelp_review_full")
    parser.add_argument("--initialization", choices=["scratch"], default="scratch")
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
    parser.add_argument(
        "--gradient_chunk_size", type=int, default=4,
        help="Number of client gradients kept on GPU before offloading the chunk to CPU.",
    )
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--min_lr", type=float, default=0.001)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--use_dirichlet", type=str, default="true")
    parser.add_argument("--label_noise", type=str, default="true")
    parser.add_argument("--seed", type=int, default=649)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", type=str, default="true")
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--save_dir", default="./save_text_switch_scratch")
    parser.add_argument("--save_every", type=int, default=50)
    args = parser.parse_args()

    if args.top_k != 2 or args.num_experts != 4:
        raise ValueError("This faithful migration fixes top_k=2 and num_experts=4.")
    if args.local_batches != 1:
        raise ValueError("The original algorithm uses exactly one client batch per round.")
    if args.gradient_chunk_size <= 0:
        raise ValueError("--gradient_chunk_size must be a positive integer.")
    if args.eval_every <= 0:
        raise ValueError("--eval_every must be a positive integer.")
    if args.tokenize_batch_size <= 0:
        raise ValueError("--tokenize_batch_size must be a positive integer.")

    set_seed(args.seed)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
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
    client_loaders, test_loader, meta_loader = get_text_data_loaders(
        dataset_name=args.dataset,
        tokenizer=tokenizer,
        num_clients=args.num_clients,
        batch_size=args.batch_size,
        meta_batch_size=args.meta_batch_size,
        metadata_size=args.metadata_size,
        max_length=args.max_length,
        use_dirichlet=args.use_dirichlet.lower() == "true",
        dirichlet_alpha=args.dirichlet_alpha,
        isnoise=args.label_noise.lower() == "true",
        seed=args.seed,
        cache_dir=args.cache_dir,
        data_dir=args.data_dir,
        tokenize_batch_size=args.tokenize_batch_size,
    )

    num_classes = {"yelp_review_full": 5, "ag_news": 4, "dbpedia_14": 14}[args.dataset]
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
    meta_net = MLP(input_size=2, hidden_size=500, num_layers=1, output_size=1).to(device)
    meta_optimizer = torch.optim.Adam(meta_net.parameters(), lr=args.meta_lr, weight_decay=0.0)
    fedavg_weight = torch.full((args.num_clients,), 1.0 / args.num_clients, device=device)
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    estimated_cpu_gradient_gib = (
        parameter_bytes * args.num_clients / (1024 ** 3)
    )
    estimated_gpu_chunk_gradient_gib = (
        parameter_bytes * min(args.gradient_chunk_size, args.num_clients) / (1024 ** 3)
    )
    available_host_ram_gib = get_available_host_ram_gib()

    # Confirm expert parameters are actually included in the trainable model.
    expert_groups = model.named_expert_parameter_groups()
    if not expert_groups:
        raise RuntimeError("No sparse expert parameters were found in the Switch encoder.")
    num_sparse_layers = len({layer for layer, _ in expert_groups})
    if len(expert_groups) != num_sparse_layers * args.num_experts:
        raise RuntimeError("Expert parameter groups are incomplete.")
    for (layer_id, expert_id), group in expert_groups.items():
        if not any(name.endswith("classifier.weight") for name, _ in group):
            raise RuntimeError(
                f"Expert {expert_id} in sparse layer {layer_id} is missing its classifier."
            )

    meta_iter = iter(meta_loader)
    best_acc = 0.0
    print(
        f"Config | dataset={args.dataset} | init=scratch | "
        f"clients={args.num_clients} | rounds={args.num_rounds} | "
        f"batch={args.batch_size} | meta_batch={args.meta_batch_size} | "
        f"metadata={args.metadata_size} | max_length={args.max_length} | "
        f"alpha={args.dirichlet_alpha} | label_noise={args.label_noise} | "
        f"seed={args.seed} | device={device} | amp_bf16={amp_enabled}",
        flush=True,
    )
    model_config = model.model_config
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    expert_parameters = sum(
        parameter.numel()
        for group in expert_groups.values()
        for _, parameter in group
    )
    print(
        f"Model | layers={model_config.num_layers} | "
        f"sparse_layers={num_sparse_layers} | hidden={model_config.d_model} | "
        f"d_ff={model_config.d_ff} | heads={model_config.num_heads} | "
        f"experts={args.num_experts} | top_k={args.top_k} | "
        f"total_params={total_parameters:,} | trainable_params={trainable_parameters:,} | "
        f"expert_params={expert_parameters:,} | "
        f"expert_classifier_heads={args.num_experts}",
        flush=True,
    )
    print(
        f"Runtime | gradient_chunk={args.gradient_chunk_size} | "
        f"eval_every={args.eval_every} | tokenizer={args.tokenizer_name}",
        flush=True,
    )
    host_memory_text = (
        f"{available_host_ram_gib:.2f} GiB"
        if available_host_ram_gib is not None else "unavailable"
    )
    print(
        f"Memory estimate | GPU_gradient_chunk={estimated_gpu_chunk_gradient_gib:.2f} GiB | "
        f"CPU_all_client_gradients={estimated_cpu_gradient_gib:.2f} GiB | "
        f"host_available={host_memory_text}",
        flush=True,
    )
    if (
        available_host_ram_gib is not None
        and estimated_cpu_gradient_gib > available_host_ram_gib * 0.8
    ):
        print(
            "WARNING | Estimated CPU gradient storage exceeds 80% of available host RAM.",
            flush=True,
        )

    for round_idx in range(args.num_rounds):
        current_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (
            1.0 + math.cos(math.pi * round_idx / args.num_rounds)
        )
        model.train()
        named_params = dict(model.named_parameters())
        param_names = list(named_params.keys())
        base_params = tuple(named_params.values())
        client_losses = []
        client_freqs = []
        client_sample_counts = []
        client_grads_cpu = []

        # Every client starts from the same current global model. Compute
        # exactly the same one-batch pseudo-gradient, but retain only one
        # configured chunk on GPU. Once a chunk is complete, move its detached
        # gradients to CPU before processing the next chunk. No local optimizer
        # step is introduced.
        for chunk_start in range(0, args.num_clients, args.gradient_chunk_size):
            chunk_end = min(
                chunk_start + args.gradient_chunk_size, args.num_clients
            )
            chunk_grads_gpu = []

            for client_id in range(chunk_start, chunk_end):
                loader = client_loaders[client_id]
                batch = next(iter(loader))
                input_ids, mask, labels = move_batch(batch, device)
                model.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    logits = model(input_ids, mask)
                ce_loss = criterion(logits.float(), labels)
                grads = torch.autograd.grad(
                    ce_loss, base_params, create_graph=False, retain_graph=False,
                    allow_unused=True
                )
                # Meta-FL uses CE-only client pseudo-gradients. Release the
                # unused auxiliary-loss graph before retaining CPU gradients.
                for _, sparse_mlp in model.sparse_layers:
                    if sparse_mlp.last_load_balance_loss is not None:
                        sparse_mlp.last_load_balance_loss = (
                            sparse_mlp.last_load_balance_loss.detach()
                        )
                grads = tuple(
                    torch.zeros_like(param) if grad is None else grad.detach()
                    for param, grad in zip(base_params, grads)
                )
                layer_freqs, _ = model.expert_statistics()
                # [sparse_layers, experts]
                freq_tensor = torch.stack(layer_freqs, dim=0).detach()
                layer_counts = []
                for _, sparse_mlp in model.sparse_layers:
                    selected = sparse_mlp.last_selected_experts
                    valid_mask = mask.bool()
                    counts = []
                    for expert_id in range(args.num_experts):
                        routed = (selected == expert_id).any(dim=-1) & valid_mask
                        counts.append(routed.any(dim=1).sum())
                    layer_counts.append(
                        torch.stack(counts).to(device=device, dtype=torch.float32)
                    )
                client_losses.append(ce_loss.detach())
                client_freqs.append(freq_tensor)
                client_sample_counts.append(torch.stack(layer_counts))
                chunk_grads_gpu.append(grads)
                del grads, logits, ce_loss

            # Keep at most gradient_chunk_size full-model gradients on GPU.
            # The CPU copies remain ordinary detached tensors; their later
            # multiplication by CPU-copied MetaNet weights remains differentiable.
            chunk_grads_cpu = [
                tuple(grad.to(device="cpu") for grad in client_gradient)
                for client_gradient in chunk_grads_gpu
            ]
            client_grads_cpu.extend(chunk_grads_cpu)
            del chunk_grads_cpu, chunk_grads_gpu

        losses = torch.stack(client_losses).view(-1, 1)
        frequencies = torch.stack(client_freqs)  # [K, sparse_layers, E]
        sample_counts = torch.stack(client_sample_counts)  # [K, sparse_layers, E]
        loss_std = losses.std(unbiased=False).clamp_min(1e-12)
        z_losses = (losses - losses.mean()) / loss_std
        features = torch.cat(
            [
                z_losses[:, None, None, :].expand(-1, num_sparse_layers, args.num_experts, -1),
                frequencies.unsqueeze(-1),
            ],
            dim=-1,
        )
        raw_weights = meta_net(features.reshape(-1, 2)).view(
            args.num_clients, num_sparse_layers, args.num_experts
        )
        expert_weights = raw_weights / raw_weights.sum(dim=0, keepdim=True).clamp_min(1e-12)

        # Keep layer index -> actual encoder block index explicit. The helper
        # aggregates CPU-offloaded gradients in chunks while preserving the
        # autograd path from Meta Loss through expert_weights to the MetaNet.
        sparse_block_ids = [layer_id for layer_id, _ in model.sparse_layers]
        expert_locations = {
            name: get_expert_location(name) for name in param_names
        }
        aggregated = aggregate_client_gradients_cpu(
            named_params=named_params,
            client_grads_cpu=client_grads_cpu,
            sample_counts_cpu=sample_counts,
            expert_weights=expert_weights,
            fedavg_weight=fedavg_weight,
            expert_locations=expert_locations,
            sparse_block_ids=sparse_block_ids,
            batch_size=args.batch_size,
            learning_rate=current_lr,
            gradient_chunk_size=args.gradient_chunk_size,
        )
        del client_grads_cpu
        # Meta update on a clean metadata mini-batch, exactly once per round.
        try:
            meta_batch = next(meta_iter)
        except StopIteration:
            meta_iter = iter(meta_loader)
            meta_batch = next(meta_iter)
        meta_ids, meta_mask, meta_labels = move_batch(meta_batch, device)
        with autocast_context(device, amp_enabled):
            meta_logits = functional_call(model, aggregated, (meta_ids, meta_mask))
        meta_loss = criterion(meta_logits.float(), meta_labels)
        meta_optimizer.zero_grad(set_to_none=True)
        meta_loss.backward()
        meta_optimizer.step()

        # Commit pseudo-model parameters to the global model after MetaNet step.
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(aggregated[name].detach())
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

        print(
            f"Round {round_idx + 1} | Client Loss: {losses.mean().item():.4f} | "
            f"Meta Loss: {meta_loss.item():.4f} | {evaluation_text}",
            flush=True,
        )
        if args.save_every > 0 and (
            (round_idx + 1) % args.save_every == 0 or round_idx == 0
        ):
            torch.save(
                {
                    "round": round_idx + 1,
                    "model": model.state_dict(),
                    "meta_net": meta_net.state_dict(),
                    "args": vars(args),
                    "best_acc": best_acc,
                },
                os.path.join(args.save_dir, f"checkpoint_round_{round_idx + 1}.pt"),
            )


if __name__ == "__main__":
    main()
