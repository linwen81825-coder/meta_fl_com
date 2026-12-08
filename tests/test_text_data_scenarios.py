import numpy as np

from dataset.dataSplit_text import (
    _apply_client_random_label_noise,
    _dirichlet_partition_with_capacities,
    _global_long_tail_indices,
    _legacy_client_capacities,
)


def test_dirichlet_partition_respects_unequal_client_capacities():
    rng = np.random.default_rng(649)
    targets = np.repeat(np.arange(4), 250)
    indices = np.arange(len(targets), dtype=np.int64)
    capacities = np.array([40, 60, 80, 100, 120], dtype=np.int64)

    clients = _dirichlet_partition_with_capacities(
        indices=indices,
        targets=targets,
        num_clients=len(capacities),
        num_classes=4,
        alpha=0.1,
        capacities=capacities,
        rng=rng,
    )

    assert [len(client) for client in clients] == capacities.tolist()
    flattened = [index for client in clients for index in client]
    assert len(flattened) == len(set(flattened))
    assert set(flattened).issubset(set(indices.tolist()))
    assert len(flattened) == int(capacities.sum())


def test_legacy_client_imbalance_capacities_match_total_and_are_unequal():
    rng = np.random.default_rng(649)
    capacities = _legacy_client_capacities(
        total_samples=120_000,
        num_clients=100,
        rng=rng,
    )

    assert int(capacities.sum()) == 120_000
    assert int(capacities.min()) > 0
    assert int(capacities.max()) > int(capacities.min())


def test_global_long_tail_uses_original_imbalance_factor_rule():
    rng = np.random.default_rng(649)
    targets = np.repeat(np.arange(4), 1_000)
    indices = np.arange(len(targets), dtype=np.int64)

    selected = _global_long_tail_indices(
        indices=indices,
        targets=targets,
        metadata_size=400,
        num_classes=4,
        imbalanced_factor=2.581,
        rng=rng,
    )
    counts = np.bincount(targets[selected], minlength=4)

    assert len(selected) == len(set(selected.tolist()))
    assert np.all(counts > 0)
    assert np.isclose(counts.max() / counts.min(), 2.581, rtol=0.01)


def test_client_random_label_noise_is_bounded_and_labels_valid():
    rng = np.random.default_rng(649)
    clean_labels = np.zeros(1_000, dtype=np.int64)

    noisy_labels, target_rate, actual_rate = _apply_client_random_label_noise(
        original_labels=clean_labels,
        num_classes=4,
        rng=rng,
    )

    assert 0.0 <= target_rate < 1.0
    assert 0.0 <= actual_rate <= target_rate
    assert noisy_labels.shape == clean_labels.shape
    assert np.all((noisy_labels >= 0) & (noisy_labels < 4))
