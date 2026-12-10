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
import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call
from transformers import AutoTokenizer

from dataset.dataSplit_text_switch import get_text_data_loaders
from model.model import MLP
from model.switch_transformer_top2 import SwitchTop2TextClassifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch, device):
    return (
        batch["input_ids"].to(device),
        batch["attention_mask"].to(device),
        batch["label"].to(device, dtype=torch.long),
    )


def get_expert_location(name):
    marker = ".mlp.experts.expert_"
    if marker not in name:
        return None
    tail = name.split(marker, 1)[1]
    expert_id = int(tail.split(".", 1)[0])
    layer_id = int(name.split(".block.", 1)[1].split(".", 1)[0])
    return layer_id, expert_id


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            input_ids, mask, labels = move_batch(batch, device)
            logits = model(input_ids, mask)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(-1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), 100.0 * correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["yelp_review_full", "ag_news", "dbpedia_14"], default="yelp_review_full")
    parser.add_argument("--initialization", choices=["pretrained", "scratch"], required=True)
    parser.add_argument("--model_name", default="google/switch-base-8")
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--num_rounds", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--meta_batch_size", type=int, default=128)
    parser.add_argument("--metadata_size", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--local_batches", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--min_lr", type=float, default=0.001)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument("--use_dirichlet", type=str, default="true")
    parser.add_argument("--label_noise", type=str, default="true")
    parser.add_argument("--seed", type=int, default=649)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--save_dir", default="./save_text_switch")
    args = parser.parse_args()

    if args.top_k != 2 or args.num_experts != 4:
        raise ValueError("This faithful migration fixes top_k=2 and num_experts=4.")
    if args.local_batches != 1:
        raise ValueError("The original algorithm uses exactly one client batch per round.")

    set_seed(args.seed)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=args.cache_dir)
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
    )

    num_classes = {"yelp_review_full": 5, "ag_news": 4, "dbpedia_14": 14}[args.dataset]
    model = SwitchTop2TextClassifier(
        num_classes=num_classes,
        model_name=args.model_name,
        initialization=args.initialization,
        num_experts=args.num_experts,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    meta_net = MLP(input_size=2, hidden_size=500, num_layers=1, output_size=1).to(device)
    meta_optimizer = torch.optim.Adam(meta_net.parameters(), lr=args.meta_lr, weight_decay=0.0)
    fedavg_weight = torch.full((args.num_clients,), 1.0 / args.num_clients, device=device)

    # Confirm expert parameters are actually included in the trainable model.
    expert_groups = model.named_expert_parameter_groups()
    if not expert_groups:
        raise RuntimeError("No sparse expert parameters were found in the Switch encoder.")
    num_sparse_layers = len({layer for layer, _ in expert_groups})
    if any(len([1 for l, e in expert_groups if l == layer and e == expert]) == 0
           for layer, expert in expert_groups):
        raise RuntimeError("Incomplete expert parameter grouping.")

    meta_iter = iter(meta_loader)
    best_acc = 0.0
    print("EXPERIMENT_CONFIG_BEGIN")
    print(f"dataset={args.dataset}")
    print(f"initialization={args.initialization}")
    print(f"checkpoint={args.model_name}")
    print(f"num_clients={args.num_clients}; clients_per_round={args.num_clients}")
    print(f"batch_size={args.batch_size}; local_batches={args.local_batches}")
    print(f"metadata_size={args.metadata_size}; meta_batch_size={args.meta_batch_size}")
    print(f"use_dirichlet={args.use_dirichlet}; dirichlet_alpha={args.dirichlet_alpha}")
    print(f"random_per_client_label_noise={args.label_noise}")
    model_config = model.model_config
    print(
        "model_architecture="
        f"encoder_layers={model_config.num_layers}; "
        f"sparse_encoder_layers={model_config.num_sparse_encoder_layers}; "
        f"d_model={model_config.d_model}; d_ff={model_config.d_ff}; "
        f"num_heads={model_config.num_heads}"
    )
    print(f"num_experts={args.num_experts}; top_k={args.top_k}; sparse_layers={num_sparse_layers}")
    print("meta_input=round_zscore_client_ce,layer_expert_valid_token_frequency")
    print("expert_aggregation=original_meta_mlp_per_layer_expert")
    print("nonexpert_aggregation=original_equal_client_fedavg")
    print("client_update=one_batch_autograd_grad_no_optimizer_step")
    print("client_loader_seed_rule=seed+1000+(client_id+1)")
    print("load_balance_coef=0.0 (same as source commit)")
    print("EXPERIMENT_CONFIG_END", flush=True)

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
        client_grads = []

        # Every client starts from the same current global model. As in the
        # source implementation, clients compute pseudo-gradients only;
        # there is no local optimizer.step().
        for client_id, loader in enumerate(client_loaders):
            batch = next(iter(loader))
            input_ids, mask, labels = move_batch(batch, device)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids, mask)
            ce_loss = criterion(logits, labels)
            grads = torch.autograd.grad(
                ce_loss, base_params, create_graph=False, retain_graph=False,
                allow_unused=True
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
                layer_counts.append(torch.stack(counts).to(device=device, dtype=torch.float32))
            client_losses.append(ce_loss.detach())
            client_freqs.append(freq_tensor)
            client_sample_counts.append(torch.stack(layer_counts))
            client_grads.append(grads)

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

        # Keep layer index -> actual encoder block index explicit.
        sparse_block_ids = [layer_id for layer_id, _ in model.sparse_layers]
        aggregated = {}
        for name, param in named_params.items():
            location = get_expert_location(name)
            if location is None:
                weight_vec = fedavg_weight
            else:
                layer_id, expert_id = location
                sparse_index = sparse_block_ids.index(layer_id)
                weight_vec = expert_weights[:, sparse_index, expert_id]

            grad_sum = torch.zeros_like(param)
            for client_id in range(args.num_clients):
                grad = client_grads[client_id][param_names.index(name)]
                if location is not None:
                    layer_id, expert_id = location
                    sparse_index = sparse_block_ids.index(layer_id)
                    n_samples = sample_counts[client_id, sparse_index, expert_id]
                    if n_samples.item() > 0:
                        grad = grad * (args.batch_size / n_samples)
                    else:
                        grad = torch.zeros_like(grad)
                grad_sum = grad_sum + weight_vec[client_id] * grad
            aggregated[name] = param - current_lr * grad_sum

        # Meta update on a clean metadata mini-batch, exactly once per round.
        try:
            meta_batch = next(meta_iter)
        except StopIteration:
            meta_iter = iter(meta_loader)
            meta_batch = next(meta_iter)
        meta_ids, meta_mask, meta_labels = move_batch(meta_batch, device)
        meta_logits = functional_call(model, aggregated, (meta_ids, meta_mask))
        meta_loss = criterion(meta_logits, meta_labels)
        meta_optimizer.zero_grad(set_to_none=True)
        meta_loss.backward()
        meta_optimizer.step()

        # Commit pseudo-model parameters to the global model after MetaNet step.
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(aggregated[name].detach())
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        best_acc = max(best_acc, test_acc)
        print(
            f"Round {round_idx + 1} | Client Loss: {losses.mean().item():.4f} | "
            f"Meta Loss: {meta_loss.item():.4f} | Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_acc:.2f}% | Best Acc: {best_acc:.2f}%",
            flush=True,
        )
        if (round_idx + 1) % 50 == 0 or round_idx == 0:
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
