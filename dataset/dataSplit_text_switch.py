"""Text dataset splitters that mirror dataset/dataSplit_LN_new.py.

Preserved protocol:
- fixed seed 649
- class-stratified clean metadata sample
- equal client capacities
- per-class Dirichlet allocation (alpha configurable)
- independent per-client random label-noise rate U(0, 1)
- clean test split and clean metadata

Local-data loading:
- ``yelp_review_full`` is read from local Parquet files by default, i.e.
  ``data/yelp_review_full/train.parquet`` and ``data/yelp_review_full/test.parquet``
  resolved against the project root (or the current working directory), so no
  Hugging Face Hub download is required at run time.
- If those files are missing, the loader falls back to the original
  ``load_dataset(dataset_id)`` Hub call and prints a warning.
"""
from collections import defaultdict, Counter
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from datasets import load_dataset


# Repository root: <root>/dataset/dataSplit_text_switch.py
_PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_IDS = {
    "yelp_review_full": ("Yelp/yelp_review_full", 5),
    "ag_news": ("fancyzhx/ag_news", 4),
    "dbpedia_14": ("fancyzhx/dbpedia_14", 14),
}

# Datasets that are mirrored locally as Parquet files. Paths are relative to a
# candidate base directory (see _resolve_local_parquet_files).
LOCAL_PARQUET_FILES = {
    "yelp_review_full": {
        "train": "data/yelp_review_full/train.parquet",
        "test": "data/yelp_review_full/test.parquet",
    },
}

# Optional environment override for the local Yelp parquet directory.
YELP_LOCAL_DIR_ENV = "YELP_REVIEW_FULL_DIR"


class EncodedTextDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=128):
        self.texts = [str(row["text"]) for row in rows]
        self.targets = [int(row["label"]) for row in rows]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        item = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": item["input_ids"].squeeze(0),
            "attention_mask": item["attention_mask"].squeeze(0),
            "label": int(self.targets[index]),
        }


def _resolve_local_parquet_files(dataset_name, data_dir=None):
    """Locate local Parquet files for ``dataset_name``.

    Returns ``{"train": <path>, "test": <path>}`` when both files exist, else
    ``None``. Candidate base directories, in order:
    an explicit ``data_dir`` (either the dataset folder itself or the project
    root), ``$YELP_REVIEW_FULL_DIR``, the current working directory, and the
    repository root that contains this file.
    """
    spec = LOCAL_PARQUET_FILES.get(dataset_name)
    if spec is None:
        return None

    candidates = []
    if data_dir is not None:
        direct = Path(data_dir).expanduser()
        # Allow data_dir pointing straight at the dataset folder.
        if (direct / "train.parquet").is_file() and (direct / "test.parquet").is_file():
            return {
                "train": str((direct / "train.parquet").resolve()),
                "test": str((direct / "test.parquet").resolve()),
            }
        candidates.append(direct)

    env_dir = os.environ.get(YELP_LOCAL_DIR_ENV)
    if env_dir:
        env_dir = Path(env_dir).expanduser()
        if (env_dir / "train.parquet").is_file() and (env_dir / "test.parquet").is_file():
            return {
                "train": str((env_dir / "train.parquet").resolve()),
                "test": str((env_dir / "test.parquet").resolve()),
            }
        candidates.append(env_dir)

    candidates.append(Path.cwd())
    candidates.append(_PROJECT_ROOT)

    for base in candidates:
        train_path = base / spec["train"]
        test_path = base / spec["test"]
        if train_path.is_file() and test_path.is_file():
            return {
                "train": str(train_path.resolve()),
                "test": str(test_path.resolve()),
            }
    return None


def _load_raw_text_dataset(dataset_name, cache_dir=None, data_dir=None, verbose=True):
    """Load a text dataset, preferring local Parquet mirrors over the Hub."""
    dataset_id, _ = DATASET_IDS[dataset_name]
    local_files = _resolve_local_parquet_files(dataset_name, data_dir=data_dir)

    if local_files is not None:
        if verbose:
            print(f"[data] Loading '{dataset_name}' from local Parquet files:")
            print(f"[data]   train: {local_files['train']}")
            print(f"[data]   test : {local_files['test']}")
        raw = load_dataset("parquet", data_files=local_files, cache_dir=cache_dir)
        if verbose:
            print(
                f"[data] Local Parquet loaded: train={len(raw['train'])} rows, "
                f"test={len(raw['test'])} rows"
            )
        return raw

    if verbose:
        print(
            f"[data] WARNING: no local Parquet files found for '{dataset_name}' "
            f"(expected ./data/{dataset_name}/train.parquet and test.parquet); "
            f"falling back to Hugging Face Hub ({dataset_id})."
        )
    return load_dataset(dataset_id, cache_dir=cache_dir)


def _stratified_metadata_indices(targets, metadata_size, num_classes, rng):
    per_class = metadata_size // num_classes
    class_indices = defaultdict(list)
    for idx, label in enumerate(targets):
        class_indices[int(label)].append(idx)
    chosen = []
    for label in range(num_classes):
        indices = class_indices[label]
        if len(indices) < per_class:
            raise ValueError(
                f"Class {label} has {len(indices)} rows; need {per_class} "
                "for the clean metadata set."
            )
        chosen.extend(rng.choice(indices, per_class, replace=False).tolist())
    chosen_set = set(chosen)
    remaining = [i for i in range(len(targets)) if i not in chosen_set]
    return chosen, remaining


def _dirichlet_equal_capacity_split(targets, indices, num_clients, alpha, rng):
    """Same allocation rule as the original image splitter: class preferences
    are Dirichlet, while each client has an identical final sample capacity.
    """
    n_per_client = len(indices) // num_clients
    total_used = n_per_client * num_clients
    indices = np.asarray(indices, dtype=np.int64).copy()
    rng.shuffle(indices)
    indices = indices[:total_used]
    labels = np.asarray(targets, dtype=np.int64)[indices]
    client_indices = [[] for _ in range(num_clients)]
    capacity = np.full(num_clients, n_per_client, dtype=np.int64)

    for class_id in sorted(set(int(x) for x in labels)):
        class_rows = indices[labels == class_id].copy()
        rng.shuffle(class_rows)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        for row_idx in class_rows:
            available = capacity > 0
            probs = proportions.copy()
            probs[~available] = 0.0
            if probs.sum() > 0:
                probs /= probs.sum()
                client_id = int(rng.choice(num_clients, p=probs))
            else:
                client_id = int(rng.choice(np.where(available)[0]))
            client_indices[client_id].append(int(row_idx))
            capacity[client_id] -= 1

    sizes = [len(x) for x in client_indices]
    if any(size != n_per_client for size in sizes):
        raise RuntimeError(f"Unequal client sizes after Dirichlet split: {sizes}")
    return client_indices


def _random_label_noise(dataset, indices, noise_rate, num_classes, rng):
    """Match original introduce_label_noise: replace selected labels with a
    uniformly sampled class (the sampled class may equal the original label).
    """
    if not indices:
        return
    n_noisy = int(noise_rate * len(indices))
    if n_noisy == 0:
        return
    selected = rng.choice(np.asarray(indices), n_noisy, replace=False)
    replacements = rng.integers(0, num_classes, size=n_noisy)
    for idx, new_label in zip(selected, replacements):
        dataset.targets[int(idx)] = int(new_label)


def get_text_data_loaders(
    dataset_name,
    tokenizer,
    num_clients=100,
    batch_size=64,
    meta_batch_size=128,
    metadata_size=1000,
    max_length=128,
    use_dirichlet=True,
    dirichlet_alpha=0.1,
    isnoise=True,
    seed=649,
    cache_dir=None,
    data_dir=None,
    verbose=True,
):
    if dataset_name not in DATASET_IDS:
        raise ValueError(f"Unsupported dataset {dataset_name}; choose {sorted(DATASET_IDS)}")
    dataset_id, num_classes = DATASET_IDS[dataset_name]
    raw = _load_raw_text_dataset(
        dataset_name, cache_dir=cache_dir, data_dir=data_dir, verbose=verbose
    )
    train_rows = raw["train"]
    test_rows = raw["test"]

    train_data = EncodedTextDataset(train_rows, tokenizer, max_length)
    test_data = EncodedTextDataset(test_rows, tokenizer, max_length)
    rng = np.random.default_rng(seed)

    metadata_indices, remaining_indices = _stratified_metadata_indices(
        train_data.targets, metadata_size, num_classes, rng
    )
    if use_dirichlet:
        client_indices = _dirichlet_equal_capacity_split(
            train_data.targets, remaining_indices, num_clients, dirichlet_alpha, rng
        )
    else:
        shuffled = np.asarray(remaining_indices, dtype=np.int64)
        rng.shuffle(shuffled)
        n_per_client = len(shuffled) // num_clients
        client_indices = [
            shuffled[i*n_per_client:(i+1)*n_per_client].tolist()
            for i in range(num_clients)
        ]

    metadata = Subset(train_data, metadata_indices)
    clean_metadata_targets = [train_data.targets[i] for i in metadata_indices]
    print("Metadata class distribution:", dict(Counter(clean_metadata_targets)))

    client_loaders = []
    for client_id, indices in enumerate(client_indices):
        noise_rate = float(rng.uniform(0.0, 1.0)) if isnoise else 0.0
        if isnoise:
            _random_label_noise(train_data, indices, noise_rate, num_classes, rng)
        print(
            f"Client {client_id + 1}: samples={len(indices)}, "
            f"noise_rate={noise_rate:.6f}, "
            f"label_distribution={dict(Counter(train_data.targets[i] for i in indices))}"
        )
        # Give each client an independent, persistent shuffle generator.
        # This makes the per-round local mini-batch sequence reproducible and
        # identical between Meta-FL and FedAvg when they use the same seed.
        client_generator = torch.Generator()
        client_generator.manual_seed(int(seed) + 1000 + client_id + 1)
        client_loaders.append(
            DataLoader(
                Subset(train_data, indices),
                batch_size=batch_size,
                shuffle=True,
                generator=client_generator,
            )
        )

    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    metadata_loader = DataLoader(metadata, batch_size=meta_batch_size, shuffle=False)
    return client_loaders, test_loader, metadata_loader
