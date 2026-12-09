"""CNN-faithful Meta-FL update rule with a Transformer backbone."""

from __future__ import annotations

import argparse
import math
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

from dataset.dataSplit_text import DATASET_NUM_CLASSES, get_text_data_loaders
from model.transformer_moe_head import MetaTransformerMoEHeadClassifier



class ClientExpertWeightNet(nn.Module):
    def __init__(self, hidden_size: int = 500):
        super().__init__()
        self.first_hidden_layer = nn.Sequential(nn.Linear(2, hidden_size), nn.ReLU())
        self.output_layer = nn.Linear(hidden_size, 1)
    def forward(self, x):
        return torch.sigmoid(self.output_layer(self.first_hidden_layer(x)))


def parse_bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(args, vocab_size: int):
    return MetaTransformerMoEHeadClassifier(
        vocab_size=vocab_size, num_classes=DATASET_NUM_CLASSES[args.dataset],
        max_length=args.max_length, hidden_dim=args.hidden_dim,
        num_heads=args.num_heads, ffn_dim=args.ffn_dim,
        num_layers=args.num_layers, num_experts=args.num_experts,
        top_k=args.top_k, expert_hidden_dim=args.expert_hidden_dim,
        dropout=args.dropout,
    )


def client_pseudo_gradients(model, train_loader, criterion, device, load_balance_coef: float):
    """Original CNN pseudo-gradient rule: one batch, no optimizer.step."""
    model.train()
    input_ids, attention_mask, labels = next(iter(train_loader))
    input_ids = input_ids.to(device, non_blocking=True)
    attention_mask = attention_mask.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    logits = model(input_ids, attention_mask)
    selected = model.fc.last_selected_experts
    if selected is None:
        raise RuntimeError("MoE head did not expose selected experts.")
    batch_size = int(labels.size(0))
    counts = torch.bincount(selected.reshape(-1), minlength=model.fc.num_experts).to(
        device=device, dtype=torch.float32
    )
    frequency = counts / float(batch_size)
    ce_loss = criterion(logits, labels)
    aux_loss = model.last_load_balance_loss
    param_items = list(model.named_params(model))
    gradients = torch.autograd.grad(
        ce_loss + load_balance_coef * aux_loss,
        tuple(param for _, param in param_items),
        create_graph=False, retain_graph=False, allow_unused=True,
    )
    pseudo_gradients = []
    for (name, param), grad in zip(param_items, gradients):
        if grad is None:
            grad = torch.zeros_like(param)
        if name.startswith("fc.experts."):
            expert_id = int(name.split(".")[2])
            count = counts[expert_id]
            grad = grad * (batch_size / count) if count.item() > 0 else torch.zeros_like(grad)
        pseudo_gradients.append(grad.detach())
    return ce_loss.detach(), aux_loss.detach(), frequency.detach(), pseudo_gradients


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

    return (
        total_loss / max(total_examples, 1),
        100.0 * total_correct / max(total_examples, 1),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Meta-FL Top-2 MoE Transformer for text classification."
    )
    parser.add_argument(
        "--dataset",
        default="ag_news",
        choices=sorted(DATASET_NUM_CLASSES),
    )
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--num_rounds", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--meta_batch_size", type=int, default=128)
    parser.add_argument("--metadata_size", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--tokenizer_name", default="bert-base-uncased")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--use_dirichlet", type=parse_bool, default=True)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1)
    parser.add_argument(
        "--data_scenario",
        choices=("none", "global_long_tail", "client_imbalance", "label_noise", "client_imbalance_label_noise"),
        default="none",
    )
    parser.add_argument("--imbalanced_factor", type=float, default=2.581)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--ffn_dim", type=int, default=256)
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--expert_hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--local_batches", type=int, default=1, help="Must be 1 to match the original CNN Meta-FL client update.")
    parser.add_argument("--lr", type=float, default=0.025)
    parser.add_argument("--min_lr", type=float, default=0.001)
    parser.add_argument("--load_balance_coef", type=float, default=0.0)
    parser.add_argument("--meta_hidden_size", type=int, default=500)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=649)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", default="./save_text")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_experts != 4 or args.top_k != 2:
        raise ValueError(
            "This experiment preset is designed for exactly 4 experts and Top-2 routing."
        )
    if args.num_clients < 1 or args.num_rounds < 1:
        raise ValueError("num_clients and num_rounds must be positive.")
    if args.local_batches != 1:
        raise ValueError("CNN-faithful Meta-FL uses exactly one client batch per round; set --local_batches 1.")
    if args.data_scenario != "none" and not args.use_dirichlet:
        raise ValueError(
            "The three requested scenarios require --use_dirichlet true "
            "with --dirichlet_alpha 0.1."
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    (
        train_loaders,
        test_loader,
        meta_loader,
        tokenizer,
    ) = get_text_data_loaders(
        dataset=args.dataset,
        num_clients=args.num_clients,
        fl_batch_size=args.batch_size,
        meta_batch_size=args.meta_batch_size,
        metadata_size=args.metadata_size,
        max_length=args.max_length,
        tokenizer_name=args.tokenizer_name,
        use_dirichlet=args.use_dirichlet,
        dirichlet_alpha=args.dirichlet_alpha,
        data_scenario=args.data_scenario,
        imbalanced_factor=args.imbalanced_factor,
        seed=args.seed,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
    )

    vocab_size = len(tokenizer)
    global_model = build_model(args, vocab_size).to(device)
    client_model = build_model(args, vocab_size).to(device)
    criterion = nn.CrossEntropyLoss()

    meta_net = ClientExpertWeightNet(args.meta_hidden_size).to(device)
    meta_optimizer = torch.optim.Adam(meta_net.parameters(), lr=args.meta_lr)
    meta_iterator = iter(meta_loader)

    fedavg_weights = torch.full(
        (args.num_clients,),
        1.0 / args.num_clients,
        dtype=torch.float32,
        device=device,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(
        args.save_dir, f"meta_top2_{args.dataset}_{timestamp}.log"
    )
    best_accuracy = 0.0

    config_lines = [
        "EXPERIMENT_CONFIG_BEGIN",
        "method=cnn_faithful_meta_expert_aggregation",
        f"dataset={args.dataset}",
        f"device={device}",
        f"num_clients={args.num_clients}",
        f"num_rounds={args.num_rounds}",
        f"batch_size={args.batch_size}",
        "local_batches=1",
        f"meta_batch_size={args.meta_batch_size}",
        f"meta_hidden_size={args.meta_hidden_size}",
        f"meta_lr={args.meta_lr}",
        "client_update=one_batch_autograd_pseudo_gradient_no_optimizer_step",
        "client_expert_gradient_normalization=batch_size_over_routed_sample_count",
        f"metadata_size={args.metadata_size}",
        f"use_dirichlet={args.use_dirichlet}",
        f"dirichlet_alpha={args.dirichlet_alpha}",
        f"data_scenario={args.data_scenario}",
        f"imbalanced_factor={args.imbalanced_factor}",
        f"max_length={args.max_length}",
        f"num_layers={args.num_layers}",
        f"hidden_dim={args.hidden_dim}",
        f"num_heads={args.num_heads}",
        f"ffn_dim={args.ffn_dim}",
        f"expert_hidden_dim={args.expert_hidden_dim}",
        "num_experts=4",
        "top_k=2",
        "routing=sample_level_top2_on_cls_representation",
        "expert_aggregation=cnn_style_meta_mlp_per_expert_client_weights",
        "nonexpert_aggregation=fedavg_equal_client_weights",
        "meta_input=standardized_client_ce_loss,sample_level_expert_activation_frequency",
        "meta_frequency_definition=expert_assignment_count_per_sample_sum_top_k",
        f"load_balance_coef={args.load_balance_coef}",
        f"lr={args.lr}",
        f"min_lr={args.min_lr}",
        "EXPERIMENT_CONFIG_END",
    ]
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("\n".join(config_lines) + "\n")
    print("\n".join(config_lines), flush=True)

    for round_index in range(args.num_rounds):
        current_lr = (
            args.min_lr
            + 0.5
            * (args.lr - args.min_lr)
            * (1.0 + math.cos(math.pi * round_index / args.num_rounds))
        )

        client_losses = []
        client_frequencies = []
        client_gradients = []

        for client_id, train_loader in enumerate(train_loaders):
            client_model.load_state_dict(global_model.state_dict(), strict=True)
            (
                client_loss,
                _client_aux_loss,
                expert_frequency,
                pseudo_gradients,
            ) = client_pseudo_gradients(
                model=client_model,
                train_loader=train_loader,
                criterion=criterion,
                device=device,
                load_balance_coef=args.load_balance_coef,
            )

            client_losses.append(client_loss)
            client_frequencies.append(expert_frequency)
            client_gradients.append(pseudo_gradients)

        client_losses_tensor = torch.tensor(
            client_losses, dtype=torch.float32, device=device
        ).view(-1, 1)
        client_frequencies_tensor = torch.stack(client_frequencies).to(device)

        loss_mean = client_losses_tensor.mean()
        loss_std = client_losses_tensor.std(unbiased=False).clamp_min(1e-12)
        standardized_losses = (client_losses_tensor - loss_mean) / loss_std

        loss_features = standardized_losses.expand(-1, args.num_experts)
        client_expert_features = torch.stack([loss_features, client_frequencies_tensor], dim=-1)
        raw_expert_weights = meta_net(client_expert_features.reshape(-1, 2)).view(
            args.num_clients, args.num_experts
        )
        expert_weights = raw_expert_weights / raw_expert_weights.sum(
            dim=0, keepdim=True
        ).clamp_min(1e-12)

        param_items = list(global_model.named_params(global_model))
        param_names = [name for name, _ in param_items]
        aggregated_gradients = []

        for param_index, param_name in enumerate(param_names):
            if param_name.startswith("fc.experts."):
                expert_id = int(param_name.split(".")[2])
                client_weights = expert_weights[:, expert_id]
            else:
                client_weights = fedavg_weights

            aggregated_gradient = torch.zeros_like(
                param_items[param_index][1], device=device
            )
            for client_id in range(args.num_clients):
                aggregated_gradient = (
                    aggregated_gradient
                    + client_gradients[client_id][param_index].to(device)
                    * client_weights[client_id]
                )
            aggregated_gradients.append(aggregated_gradient)

        # The pseudo model keeps the graph from meta weights to the metadata loss.
        pseudo_model = build_model(args, vocab_size).to(device)
        pseudo_model.load_state_dict(global_model.state_dict(), strict=True)
        pseudo_model.update_params(
            lr_inner=current_lr,
            source_params=aggregated_gradients,
        )

        try:
            meta_batch = next(meta_iterator)
        except StopIteration:
            meta_iterator = iter(meta_loader)
            meta_batch = next(meta_iterator)

        meta_input_ids, meta_attention_mask, meta_labels = meta_batch
        meta_input_ids = meta_input_ids.to(device, non_blocking=True)
        meta_attention_mask = meta_attention_mask.to(device, non_blocking=True)
        meta_labels = meta_labels.to(device, non_blocking=True)

        pseudo_model.train()
        meta_logits = pseudo_model(meta_input_ids, meta_attention_mask)
        meta_loss = criterion(meta_logits, meta_labels)

        meta_optimizer.zero_grad(set_to_none=True)
        meta_loss.backward()
        meta_optimizer.step()

        global_model.load_state_dict(pseudo_model.state_dict(), strict=True)

        test_loss, test_accuracy = evaluate(
            global_model, test_loader, criterion, device
        )
        average_client_loss = float(client_losses_tensor.mean().item())
        best_accuracy = max(best_accuracy, test_accuracy)

        message = (
            f"Round {round_index + 1} | "
            f"Client CE: {average_client_loss:.4f} | "
            f"Meta Loss: {meta_loss.item():.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_accuracy:.2f}% | "
            f"Best Acc: {best_accuracy:.2f}%"
        )
        print(message, flush=True)
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(message + "\n")

        checkpoint = {
            "round": round_index + 1,
            "model_state_dict": global_model.state_dict(),
            "meta_net_state_dict": meta_net.state_dict(),
            "args": vars(args),
            "tokenizer_name": args.tokenizer_name,
        }
        torch.save(
            checkpoint,
            os.path.join(
                args.save_dir, f"meta_top2_{args.dataset}_latest.pt"
            ),
        )

    print(f"Training log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
