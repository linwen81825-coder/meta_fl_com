"""FedAvg baseline for AG News + four-expert Top-2 MoE Transformer."""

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


EXPERT_PATTERN = re.compile(r"^layers\.(\d+)\.moe\.experts\.(\d+)\.")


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
        vocab_size=vocab_size,
        num_classes=DATASET_NUM_CLASSES[args.dataset],
        max_length=args.max_length,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        num_layers=args.num_layers,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=args.expert_hidden_dim,
        dropout=args.dropout,
    )


def make_optimizer_params_leaf(model):
    """Return trainable leaf tensors and re-register them on the MetaModule.

    The model stores its differentiable weights as buffers for MetaModule
    compatibility. Moving such buffers to CUDA can make them non-leaf tensors;
    torch.optim.SGD rejects those. Detaching and re-registering each tensor
    preserves its value while making it a fresh leaf for ordinary FedAvg SGD.
    """
    optimizer_params = []
    for name, param in list(model.named_params(model)):
        leaf_param = param.detach().requires_grad_(True)
        model.set_param(model, name, leaf_param)
        optimizer_params.append(leaf_param)
    return optimizer_params


def local_train(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    load_balance_coef,
    local_batches,
):
    model.train()
    total_loss = 0.0
    batches_seen = 0

    for batch_index, (input_ids, attention_mask, labels) in enumerate(train_loader):
        if batch_index >= local_batches:
            break

        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids, attention_mask)
        cross_entropy_loss = criterion(logits, labels)
        loss = (
            cross_entropy_loss
            + load_balance_coef * model.last_load_balance_loss
        )
        loss.backward()

        for param_name, param in model.named_params(model):
            if param.grad is None:
                continue
            if not param_name.startswith("fc.experts."):
                continue

            expert_id = int(param_name.split(".")[2])
            selected = model.fc.last_selected_experts
            routed_count = (selected == expert_id).sum().to(param.grad.dtype)
            valid_count = float(input_ids.size(0))
            if routed_count.item() > 0:
                param.grad.mul_(valid_count / routed_count)
            else:
                param.grad.zero_()

        optimizer.step()
        total_loss += float(cross_entropy_loss.detach().item())
        batches_seen += 1

    if batches_seen == 0:
        raise RuntimeError("Client DataLoader produced no training batches.")
    return total_loss / batches_seen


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
        description="FedAvg Top-2 MoE Transformer baseline for text classification."
    )
    parser.add_argument(
        "--dataset",
        default="ag_news",
        choices=sorted(DATASET_NUM_CLASSES),
    )
    parser.add_argument("--num_clients", type=int, default=100)
    parser.add_argument("--num_rounds", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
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
    parser.add_argument("--expert_hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--local_batches", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--load_balance_coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=649)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", default="./save_text")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_clients < 1 or args.num_rounds < 1:
        raise ValueError("num_clients and num_rounds must be positive.")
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
        _meta_loader,
        tokenizer,
    ) = get_text_data_loaders(
        dataset=args.dataset,
        num_clients=args.num_clients,
        fl_batch_size=args.batch_size,
        meta_batch_size=args.batch_size,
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

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(
        args.save_dir, f"fedavg_top2_{args.dataset}_{timestamp}.log"
    )
    best_accuracy = 0.0

    config = [
        "EXPERIMENT_CONFIG_BEGIN",
        "method=fedavg",
        f"dataset={args.dataset}",
        f"device={device}",
        f"num_clients={args.num_clients}",
        f"num_rounds={args.num_rounds}",
        f"batch_size={args.batch_size}",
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
        "num_experts=4",
        "top_k=2",
        "model=transformer_dense_encoder_single_sample_level_top2_moe_head",
        "routing=sample_level_top2_on_cls_representation",
        "aggregation=equal_client_fedavg",
        f"load_balance_coef={args.load_balance_coef}",
        f"lr={args.lr}",
        "EXPERIMENT_CONFIG_END",
    ]
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("\n".join(config) + "\n")
    print("\n".join(config), flush=True)

    for round_index in range(args.num_rounds):
        current_lr = args.lr * 0.5 * (
            1.0 + math.cos(math.pi * round_index / args.num_rounds)
        )
        global_state_cpu = {
            name: value.detach().cpu().clone()
            for name, value in global_model.state_dict().items()
        }
        update_sums = {
            name: torch.zeros_like(value)
            for name, value in global_state_cpu.items()
        }
        client_losses = []

        for client_id, train_loader in enumerate(train_loaders):
            client_model.load_state_dict(
                global_model.state_dict(), strict=True
            )
            optimizer = torch.optim.SGD(
                make_optimizer_params_leaf(client_model),
                lr=current_lr,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
            )
            client_loss = local_train(
                model=client_model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                load_balance_coef=args.load_balance_coef,
                local_batches=args.local_batches,
            )
            client_losses.append(client_loss)

            local_state = client_model.state_dict()
            for name, value in local_state.items():
                update_sums[name].add_(
                    value.detach().cpu() - global_state_cpu[name]
                )

        updated_state = {}
        for name, global_value in global_state_cpu.items():
            updated_state[name] = (
                global_value + update_sums[name] / args.num_clients
            ).to(device=global_value.device, dtype=global_value.dtype)

        global_model.load_state_dict(updated_state, strict=True)

        test_loss, test_accuracy = evaluate(
            global_model, test_loader, criterion, device
        )
        average_client_loss = float(np.mean(client_losses))
        best_accuracy = max(best_accuracy, test_accuracy)

        message = (
            f"Round {round_index + 1} | "
            f"Client CE: {average_client_loss:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_accuracy:.2f}% | "
            f"Best Acc: {best_accuracy:.2f}%"
        )
        print(message, flush=True)
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(message + "\n")

        torch.save(
            {
                "round": round_index + 1,
                "model_state_dict": global_model.state_dict(),
                "args": vars(args),
                "tokenizer_name": args.tokenizer_name,
            },
            os.path.join(
                args.save_dir, f"fedavg_top2_{args.dataset}_latest.pt"
            ),
        )

    print(f"Training log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
