"""Local-Parquet text data pipeline for federated text classification.

Supports AG News, DBPedia-14, and Yelp Review Full. A class-balanced
metadata subset is reserved before IID or equal-size Dirichlet partitioning.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


DATASET_NUM_CLASSES = {
    "ag_news": 4,
    "dbpedia_14": 14,
    "yelp_review_full": 5,
}


class EncodedHFDataset(Dataset):
    """Small adapter exposing Hugging Face rows as (input_ids, mask, label)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[int(index)]
        return (
            row["input_ids"].long(),
            row["attention_mask"].long(),
            row["label"].long(),
        )


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _balanced_metadata_indices(
    targets: np.ndarray,
    metadata_size: int,
    num_classes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if metadata_size <= 0:
        raise ValueError("metadata_size must be positive.")

    base, remainder = divmod(metadata_size, num_classes)
    selected: List[int] = []

    for class_id in range(num_classes):
        class_indices = np.flatnonzero(targets == class_id)
        required = base + (1 if class_id < remainder else 0)
        if len(class_indices) < required:
            raise ValueError(
                f"Class {class_id} has {len(class_indices)} samples, "
                f"but metadata needs {required}."
            )
        chosen = rng.choice(class_indices, size=required, replace=False)
        selected.extend(chosen.tolist())

    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def _iid_partition(
    indices: np.ndarray,
    num_clients: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    shuffled = indices.copy()
    rng.shuffle(shuffled)
    per_client = len(shuffled) // num_clients
    usable = shuffled[: per_client * num_clients]
    return [
        chunk.astype(np.int64).tolist()
        for chunk in np.array_split(usable, num_clients)
    ]


def _dirichlet_partition_equal_size(
    indices: np.ndarray,
    targets: np.ndarray,
    num_clients: int,
    num_classes: int,
    alpha: float,
    rng: np.random.Generator,
) -> List[List[int]]:
    """Dirichlet label skew with exactly equal client sample counts."""
    if alpha <= 0:
        raise ValueError("dirichlet_alpha must be greater than zero.")

    shuffled = indices.copy()
    rng.shuffle(shuffled)
    per_client = len(shuffled) // num_clients
    usable = shuffled[: per_client * num_clients]

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    remaining_capacity = np.full(num_clients, per_client, dtype=np.int64)

    for class_id in range(num_classes):
        class_indices = usable[targets[usable] == class_id].copy()
        rng.shuffle(class_indices)
        if len(class_indices) == 0:
            continue

        proportions = rng.dirichlet(
            np.full(num_clients, alpha, dtype=np.float64)
        )
        proposed_clients = rng.choice(
            num_clients,
            size=len(class_indices),
            p=proportions,
        )

        overflow: List[int] = []
        for sample_idx, client_id in zip(class_indices, proposed_clients):
            if remaining_capacity[client_id] > 0:
                client_indices[int(client_id)].append(int(sample_idx))
                remaining_capacity[client_id] -= 1
            else:
                overflow.append(int(sample_idx))

        # Reassign only overflow samples, preserving exact client capacities.
        for sample_idx in overflow:
            available = remaining_capacity > 0
            probabilities = proportions * available
            if probabilities.sum() <= 0:
                probabilities = available.astype(np.float64)
            probabilities = probabilities / probabilities.sum()
            client_id = int(rng.choice(num_clients, p=probabilities))
            client_indices[client_id].append(sample_idx)
            remaining_capacity[client_id] -= 1

    if np.any(remaining_capacity != 0):
        raise RuntimeError(
            "Dirichlet partition failed to fill equal client capacities: "
            f"{remaining_capacity.tolist()}"
        )

    return client_indices


def get_text_data_loaders(
    dataset: str = "ag_news",
    num_clients: int = 100,
    fl_batch_size: int = 32,
    meta_batch_size: int = 32,
    metadata_size: int = 1000,
    max_length: int = 128,
    tokenizer_name: str = "bert-base-uncased",
    use_dirichlet: bool = False,
    dirichlet_alpha: float = 0.1,
    seed: int = 649,
    num_workers: int = 0,
    cache_dir: str | None = None,
):
    """Return client loaders, test loader, metadata loader, and tokenizer."""
    if dataset not in DATASET_NUM_CLASSES:
        raise ValueError(
            f"Unsupported dataset {dataset!r}. "
            f"Choose from {sorted(DATASET_NUM_CLASSES)}."
        )
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1.")
    if fl_batch_size < 1 or meta_batch_size < 1:
        raise ValueError("Batch sizes must be at least 1.")
    if max_length < 4:
        raise ValueError("max_length must be at least 4.")

    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "NLP dependencies are missing. Install them with "
            "`pip install -r requirements-nlp.txt`."
        ) from exc

    set_random_seed(seed)
    rng = np.random.default_rng(seed)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=True,
        cache_dir=cache_dir,
        local_files_only=True,
    )

    data_dir = Path("data") / dataset
    train_path = data_dir / "train.parquet"
    test_path = data_dir / "test.parquet"
    missing_files = [
        str(path) for path in (train_path, test_path) if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Missing local {dataset} Parquet file(s): {missing_files}. "
            f"Place train.parquet and test.parquet under {data_dir}."
        )

    raw = load_dataset(
        "parquet",
        data_files={
            "train": str(train_path),
            "test": str(test_path),
        },
    )

    def tokenize_batch(batch):
        if dataset == "dbpedia_14":
            texts = [
                f"{title}. {content}"
                for title, content in zip(batch["title"], batch["content"])
            ]
        else:
            texts = batch["text"]
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    encoded_train = raw["train"].map(
        tokenize_batch,
        batched=True,
        remove_columns=[
            column for column in raw["train"].column_names if column != "label"
        ],
        desc=f"Tokenizing {dataset} train split",
    )
    encoded_test = raw["test"].map(
        tokenize_batch,
        batched=True,
        remove_columns=[
            column for column in raw["test"].column_names if column != "label"
        ],
        desc=f"Tokenizing {dataset} test split",
    )

    columns = ["input_ids", "attention_mask", "label"]
    encoded_train.set_format(type="torch", columns=columns)
    encoded_test.set_format(type="torch", columns=columns)

    train_dataset = EncodedHFDataset(encoded_train)
    test_dataset = EncodedHFDataset(encoded_test)
    targets = np.asarray(raw["train"]["label"], dtype=np.int64)

    num_classes = DATASET_NUM_CLASSES[dataset]
    if len(train_dataset) <= metadata_size:
        raise ValueError(
            f"metadata_size={metadata_size} must be smaller than "
            f"the {dataset} training set ({len(train_dataset)})."
        )

    metadata_indices = _balanced_metadata_indices(
        targets=targets,
        metadata_size=metadata_size,
        num_classes=num_classes,
        rng=rng,
    )
    metadata_mask = np.ones(len(train_dataset), dtype=bool)
    metadata_mask[metadata_indices] = False
    remaining_indices = np.flatnonzero(metadata_mask).astype(np.int64)

    if use_dirichlet:
        client_indices = _dirichlet_partition_equal_size(
            indices=remaining_indices,
            targets=targets,
            num_clients=num_clients,
            num_classes=num_classes,
            alpha=dirichlet_alpha,
            rng=rng,
        )
    else:
        client_indices = _iid_partition(
            indices=remaining_indices,
            num_clients=num_clients,
            rng=rng,
        )

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    client_loaders = [
        DataLoader(
            Subset(train_dataset, indices),
            batch_size=fl_batch_size,
            shuffle=True,
            **loader_kwargs,
        )
        for indices in client_indices
    ]

    metadata_loader = DataLoader(
        Subset(train_dataset, metadata_indices.tolist()),
        batch_size=meta_batch_size,
        shuffle=True,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=fl_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    client_sizes = [len(indices) for indices in client_indices]
    print(
        f"{dataset} split | "
        f"train={len(train_dataset)} | "
        f"metadata={len(metadata_indices)} | "
        f"clients={num_clients} | "
        f"client_samples={client_sizes[0]} each | "
        f"partition={'Dirichlet' if use_dirichlet else 'IID'}"
    )

    return client_loaders, test_loader, metadata_loader, tokenizer


def get_agnews_data_loaders(**kwargs):
    """Backward-compatible AG News loader."""
    return get_text_data_loaders(dataset="ag_news", **kwargs)
