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
from torch.nn.utils.rnn import pad_sequence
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
    """Tokenize once and store compact ragged int32 token arrays.

    The previous implementation invoked the tokenizer in every __getitem__
    call, which repeated CPU tokenization for every client and every round.
    Here tokenization is performed once in batches; DataLoader collates each
    mini-batch with dynamic right padding.
    """

    def __init__(
        self,
        rows,
        tokenizer,
        max_length=128,
        tokenize_batch_size=1024,
    ):
        if hasattr(rows, "column_names"):
            # Hugging Face Dataset: fetch text in small slices rather than
            # materializing all 650k Yelp strings in a second Python list.
            total_rows = len(rows)
            labels = rows["label"]
            get_text_batch = lambda start, end: rows[start:end]["text"]
        elif isinstance(rows, dict):
            total_rows = len(rows["text"])
            labels = rows["label"]
            get_text_batch = lambda start, end: rows["text"][start:end]
        else:
            total_rows = len(rows)
            labels = [row["label"] for row in rows]
            get_text_batch = lambda start, end: [
                rows[index]["text"] for index in range(start, end)
            ]

        self.targets = np.asarray(labels, dtype=np.int64)
        self.pad_token_id = tokenizer.pad_token_id
        self.max_length = int(max_length)
        if self.pad_token_id is None:
            raise ValueError("The tokenizer must define pad_token_id.")

        flat_chunks = []
        length_chunks = []
        for start in range(0, total_rows, int(tokenize_batch_size)):
            end = min(start + int(tokenize_batch_size), total_rows)
            batch_texts = [str(text) for text in get_text_batch(start, end)]
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                add_special_tokens=True,
            )
            sequences = encoded["input_ids"]
            safe_sequences = []
            for sequence in sequences:
                if len(sequence) == 0:
                    fallback_id = tokenizer.eos_token_id
                    if fallback_id is None:
                        fallback_id = tokenizer.unk_token_id
                    if fallback_id is None:
                        fallback_id = self.pad_token_id
                    sequence = [int(fallback_id)]
                safe_sequences.append(sequence)

            lengths = np.asarray(
                [len(sequence) for sequence in safe_sequences],
                dtype=np.int32,
            )
            flat = np.fromiter(
                (token_id for sequence in safe_sequences for token_id in sequence),
                dtype=np.int32,
                count=int(lengths.sum()),
            )
            flat_chunks.append(flat)
            length_chunks.append(lengths)

        self.flat_input_ids = (
            np.concatenate(flat_chunks)
            if flat_chunks
            else np.empty(0, dtype=np.int32)
        )
        lengths = (
            np.concatenate(length_chunks)
            if length_chunks
            else np.empty(0, dtype=np.int32)
        )
        self.offsets = np.empty(len(lengths) + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(lengths, dtype=np.int64, out=self.offsets[1:])

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        token_ids = self.flat_input_ids[start:end].astype(
            np.int64, copy=True
        )
        return {
            "input_ids": torch.from_numpy(token_ids),
            "label": int(self.targets[index]),
        }


def make_text_collate_fn(pad_token_id):
    """Dynamically pad only to the longest sequence in each mini-batch."""

    def collate_text_batch(examples):
        sequences = [example["input_ids"] for example in examples]
        input_ids = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=int(pad_token_id),
        )
        attention_mask = torch.zeros_like(input_ids, dtype=torch.long)
        for row_index, sequence in enumerate(sequences):
            attention_mask[row_index, : sequence.numel()] = 1
        labels = torch.tensor(
            [int(example["label"]) for example in examples],
            dtype=torch.long,
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": labels,
        }

    return collate_text_batch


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
    tokenize_batch_size=1024,
):
    if dataset_name not in DATASET_IDS:
        raise ValueError(f"Unsupported dataset {dataset_name}; choose {sorted(DATASET_IDS)}")
    dataset_id, num_classes = DATASET_IDS[dataset_name]
    raw = _load_raw_text_dataset(
        dataset_name, cache_dir=cache_dir, data_dir=data_dir, verbose=verbose
    )
    train_rows = raw["train"]
    test_rows = raw["test"]

    train_data = EncodedTextDataset(
        train_rows, tokenizer, max_length, tokenize_batch_size
    )
    test_data = EncodedTextDataset(
        test_rows, tokenizer, max_length, tokenize_batch_size
    )
    collate_fn = make_text_collate_fn(tokenizer.pad_token_id)
    if verbose:
        print(
            f"[data] Tokenized once: train={len(train_data)} rows, "
            f"test={len(test_data)} rows, max_length={max_length}"
        )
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
    if verbose:
        print(
            "[data] Clean metadata class distribution:",
            dict(Counter(clean_metadata_targets)),
        )

    client_loaders = []
    client_sizes = []
    client_noise_rates = []
    for client_id, indices in enumerate(client_indices):
        noise_rate = float(rng.uniform(0.0, 1.0)) if isnoise else 0.0
        if isnoise:
            _random_label_noise(train_data, indices, noise_rate, num_classes, rng)
        client_sizes.append(len(indices))
        client_noise_rates.append(noise_rate)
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
                collate_fn=collate_fn,
            )
        )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    metadata_loader = DataLoader(
        metadata,
        batch_size=meta_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    if verbose:
        print(
            f"[data] Split complete: clients={num_clients}, "
            f"client_size_min={min(client_sizes)}, "
            f"client_size_max={max(client_sizes)}, "
            f"noise_rate_mean={float(np.mean(client_noise_rates)):.4f}, "
            f"noise_rate_min={float(np.min(client_noise_rates)):.4f}, "
            f"noise_rate_max={float(np.max(client_noise_rates)):.4f}"
        )
    return client_loaders, test_loader, metadata_loader
