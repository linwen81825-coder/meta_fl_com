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

CLIENT_IMBALANCE_SCENARIOS = {
    "client_imbalance",
    "client_imbalance_label_noise",
}
CLIENT_LABEL_NOISE_SCENARIOS = {
    "label_noise",
    "client_imbalance_label_noise",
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

class LabelOverrideSubset(Dataset):
    """A client-local view with overridden labels; the source dataset stays clean."""

    def __init__(self, dataset, indices, labels):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        if len(self.indices) != len(self.labels):
            raise ValueError("indices and labels must have the same length.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        input_ids, attention_mask, _ = self.dataset[int(self.indices[index])]
        return (
            input_ids,
            attention_mask,
            torch.tensor(int(self.labels[index]), dtype=torch.long),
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


def _equal_client_capacities(
    total_samples: int,
    num_clients: int,
) -> np.ndarray:
    per_client = total_samples // num_clients
    if per_client < 1:
        raise ValueError(
            f"Only {total_samples} client samples for {num_clients} clients."
        )
    return np.full(num_clients, per_client, dtype=np.int64)


def _legacy_client_capacities(
    total_samples: int,
    num_clients: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Reproduce the project's old clients_rand() sample-count rule."""
    if num_clients == 1:
        return np.asarray([total_samples], dtype=np.int64)

    random_weights = rng.integers(10, 100, size=num_clients - 1)
    denominator = int(random_weights.sum()) + 50
    capacities = (
        random_weights.astype(np.float64) / denominator * total_samples
    ).astype(np.int64)
    last_client_count = total_samples - int(capacities.sum())
    capacities = np.append(capacities, last_client_count).astype(np.int64)

    if np.any(capacities <= 0):
        raise ValueError(
            "The legacy client-imbalance rule produced an empty client. "
            "Increase the training-set size or reduce num_clients."
        )
    return capacities


def _dirichlet_partition_with_capacities(
    indices: np.ndarray,
    targets: np.ndarray,
    num_clients: int,
    num_classes: int,
    alpha: float,
    capacities: np.ndarray,
    rng: np.random.Generator,
) -> List[List[int]]:
    """Dirichlet label skew while respecting requested client sample counts."""
    if alpha <= 0:
        raise ValueError("dirichlet_alpha must be greater than zero.")
    capacities = np.asarray(capacities, dtype=np.int64)
    if capacities.shape != (num_clients,) or np.any(capacities <= 0):
        raise ValueError("capacities must contain one positive size per client.")

    total_capacity = int(capacities.sum())
    if total_capacity > len(indices):
        raise ValueError(
            f"Client capacities require {total_capacity} samples, "
            f"but only {len(indices)} are available."
        )

    shuffled = np.asarray(indices, dtype=np.int64).copy()
    rng.shuffle(shuffled)
    usable = shuffled[:total_capacity]

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    remaining_capacity = capacities.copy()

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
            client_id = int(client_id)
            if remaining_capacity[client_id] > 0:
                client_indices[client_id].append(int(sample_idx))
                remaining_capacity[client_id] -= 1
            else:
                overflow.append(int(sample_idx))

        # Reassign overflow samples only to clients with remaining capacity.
        for sample_idx in overflow:
            available = remaining_capacity > 0
            probabilities = proportions * available
            if probabilities.sum() <= 0:
                probabilities = available.astype(np.float64)
            probabilities = probabilities / probabilities.sum()
            client_id = int(rng.choice(num_clients, p=probabilities))
            client_indices[client_id].append(int(sample_idx))
            remaining_capacity[client_id] -= 1

    if np.any(remaining_capacity != 0):
        raise RuntimeError(
            "Dirichlet partition failed to fill requested client capacities: "
            f"{remaining_capacity.tolist()}"
        )
    return client_indices


def _dirichlet_partition_equal_size(
    indices: np.ndarray,
    targets: np.ndarray,
    num_clients: int,
    num_classes: int,
    alpha: float,
    rng: np.random.Generator,
) -> List[List[int]]:
    """Backward-compatible equal-size Dirichlet partition."""
    capacities = _equal_client_capacities(len(indices), num_clients)
    return _dirichlet_partition_with_capacities(
        indices=indices,
        targets=targets,
        num_clients=num_clients,
        num_classes=num_classes,
        alpha=alpha,
        capacities=capacities,
        rng=rng,
    )


def _global_long_tail_indices(
    indices: np.ndarray,
    targets: np.ndarray,
    metadata_size: int,
    num_classes: int,
    imbalanced_factor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply the original CNN long-tail rule to the client-training pool."""
    if imbalanced_factor <= 1.0:
        raise ValueError("imbalanced_factor must be greater than 1.0.")
    if num_classes <= 1:
        return np.asarray(indices, dtype=np.int64)

    # Match dataSplit_LN_new.py: reserve balanced metadata first, then
    # compute the per-class head count from the remaining training pool.
    sample_num = int((len(targets) - metadata_size) / num_classes)
    requested_counts = [
        int(
            sample_num
            / (imbalanced_factor ** (class_index / (num_classes - 1)))
        )
        for class_index in range(num_classes)
    ]
    # The original implementation shuffles the class-count list so that
    # the identity of head/tail classes is randomized.
    rng.shuffle(requested_counts)

    selected: List[int] = []
    actual_counts = []
    for class_id in range(num_classes):
        class_indices = np.asarray(indices, dtype=np.int64)
        class_indices = class_indices[targets[class_indices] == class_id].copy()
        rng.shuffle(class_indices)
        chosen = class_indices[:requested_counts[class_id]]
        selected.extend(chosen.tolist())
        actual_counts.append(len(chosen))

    rng.shuffle(selected)
    print(
        "Global long-tail class counts:",
        actual_counts,
        "| requested:",
        requested_counts,
        "| factor:",
        imbalanced_factor,
        flush=True,
    )
    if not selected:
        raise ValueError("Global long-tail sampling produced an empty client pool.")
    return np.asarray(selected, dtype=np.int64)


def _apply_client_random_label_noise(
    original_labels: np.ndarray,
    num_classes: int,
    rng: np.random.Generator,
):
    """Match the old CNN rule: each client independently gets U(0, 1) noise."""
    clean_labels = np.asarray(original_labels, dtype=np.int64)
    noisy_labels = clean_labels.copy()
    noise_rate = float(rng.uniform(0.0, 1.0))
    num_selected = int(noise_rate * len(noisy_labels))

    if num_selected > 0:
        selected_positions = rng.choice(
            len(noisy_labels),
            size=num_selected,
            replace=False,
        )
        replacement_labels = rng.integers(
            0,
            num_classes,
            size=num_selected,
        )
        changed_count = int(
            np.count_nonzero(
                replacement_labels != noisy_labels[selected_positions]
            )
        )
        noisy_labels[selected_positions] = replacement_labels
    else:
        changed_count = 0

    actual_noise_rate = changed_count / max(len(noisy_labels), 1)
    return noisy_labels, noise_rate, actual_noise_rate


def get_text_data_loaders(
    dataset: str = "ag_news",
    num_clients: int = 100,
    fl_batch_size: int = 32,
    meta_batch_size: int = 32,
    metadata_size: int = 1000,
    max_length: int = 128,
    tokenizer_name: str = "bert-base-uncased",
    use_dirichlet: bool = True,
    dirichlet_alpha: float = 0.1,
    data_scenario: str = "none",
    imbalanced_factor: float = 2.581,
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
    valid_scenarios = {
        "none",
        "global_long_tail",
        "client_imbalance",
        "label_noise",
        "client_imbalance_label_noise",
    }
    if data_scenario not in valid_scenarios:
        raise ValueError(
            f"Unsupported data_scenario {data_scenario!r}; "
            f"choose from {sorted(valid_scenarios)}."
        )
    if data_scenario != "none" and not use_dirichlet:
        raise ValueError(
            "The requested text scenarios require Dirichlet partitioning. "
            "Use --use_dirichlet true --dirichlet_alpha 0.1."
        )
    if data_scenario == "global_long_tail" and imbalanced_factor <= 1.0:
        raise ValueError("imbalanced_factor must be greater than 1.0.")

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

    partition_indices = remaining_indices
    if data_scenario == "global_long_tail":
        partition_indices = _global_long_tail_indices(
            indices=remaining_indices,
            targets=targets,
            metadata_size=metadata_size,
            num_classes=num_classes,
            imbalanced_factor=imbalanced_factor,
            rng=rng,
        )

    if data_scenario in CLIENT_IMBALANCE_SCENARIOS:
        client_capacities = _legacy_client_capacities(
            total_samples=len(partition_indices),
            num_clients=num_clients,
            rng=rng,
        )
    else:
        client_capacities = _equal_client_capacities(
            total_samples=len(partition_indices),
            num_clients=num_clients,
        )

    if use_dirichlet:
        client_indices = _dirichlet_partition_with_capacities(
            indices=partition_indices,
            targets=targets,
            num_clients=num_clients,
            num_classes=num_classes,
            alpha=dirichlet_alpha,
            capacities=client_capacities,
            rng=rng,
        )
    else:
        client_indices = _iid_partition(
            indices=partition_indices,
            num_clients=num_clients,
            rng=rng,
        )

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    client_datasets = []
    client_noise_summary = []
    for client_id, indices in enumerate(client_indices):
        if data_scenario in CLIENT_LABEL_NOISE_SCENARIOS:
            noisy_labels, target_noise_rate, actual_noise_rate = (
                _apply_client_random_label_noise(
                    original_labels=targets[indices],
                    num_classes=num_classes,
                    rng=rng,
                )
            )
            client_datasets.append(
                LabelOverrideSubset(train_dataset, indices, noisy_labels)
            )
            client_noise_summary.append(
                (client_id, target_noise_rate, actual_noise_rate)
            )
        else:
            client_datasets.append(Subset(train_dataset, indices))

    client_loaders = [
        DataLoader(
            client_dataset,
            batch_size=fl_batch_size,
            shuffle=True,
            **loader_kwargs,
        )
        for client_dataset in client_datasets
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
    used_indices = (
        np.concatenate([np.asarray(x, dtype=np.int64) for x in client_indices])
        if client_indices
        else np.asarray([], dtype=np.int64)
    )
    global_class_counts = np.bincount(
        targets[used_indices], minlength=num_classes
    ).tolist()
    print(
        f"{dataset} split | "
        f"scenario={data_scenario} | "
        f"train={len(train_dataset)} | "
        f"metadata={len(metadata_indices)} (balanced and clean) | "
        f"clients={num_clients} | "
        f"client_samples_min={min(client_sizes)} | "
        f"client_samples_max={max(client_sizes)} | "
        f"client_samples_total={sum(client_sizes)} | "
        f"global_client_class_counts={global_class_counts} | "
        f"partition={'Dirichlet(alpha=' + str(dirichlet_alpha) + ')' if use_dirichlet else 'IID'}",
        flush=True,
    )
    if client_noise_summary:
        for client_id, target_rate, actual_rate in client_noise_summary:
            print(
                f"Client {client_id + 1} label noise | "
                f"target_rate={target_rate:.4f} | "
                f"actual_changed_rate={actual_rate:.4f}",
                flush=True,
            )

    return client_loaders, test_loader, metadata_loader, tokenizer


def get_agnews_data_loaders(**kwargs):
    """Backward-compatible AG News loader."""
    return get_text_data_loaders(dataset="ag_news", **kwargs)
