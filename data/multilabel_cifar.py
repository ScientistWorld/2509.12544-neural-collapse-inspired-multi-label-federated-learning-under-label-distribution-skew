from __future__ import annotations

import pickle
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass(frozen=True)
class MultiLabelCifarData:
    train_images: np.ndarray
    train_labels: np.ndarray
    val_images: np.ndarray
    val_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    client_indices: list[np.ndarray]


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        self.images = images
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = torch.from_numpy(self.images[idx]).float().permute(2, 0, 1) / 255.0
        image = (image - 0.5) / 0.5
        label = torch.from_numpy(self.labels[idx])
        return image, label


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(batch["labels"], dtype=np.int64)
    return images, labels


def load_cifar10(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = Path(root)
    if (root / "cifar-10-batches-py").exists():
        root = root / "cifar-10-batches-py"
    train_images, train_labels = [], []
    for i in range(1, 6):
        images, labels = _load_batch(root / f"data_batch_{i}")
        train_images.append(images)
        train_labels.append(labels)
    test_images, test_labels = _load_batch(root / "test_batch")
    return (
        np.concatenate(train_images, axis=0),
        np.concatenate(train_labels, axis=0),
        test_images,
        test_labels,
    )


def _make_canvas(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    canvas = np.zeros((64, 64, 3), dtype=np.uint8)
    canvas[:32, :32] = left
    canvas[32:, 32:] = right
    return canvas


def _upscale_single(image: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)


def make_multilabel_split(
    cifar_root: Path,
    *,
    seed: int,
    pairs_per_combo: int,
    singles_per_class: int,
    test_pairs_per_combo: int,
    val_fraction: float,
    num_clients: int,
    beta: float,
    gamma: float,
) -> MultiLabelCifarData:
    rng = np.random.default_rng(seed)
    train_x, train_y, test_x, test_y = load_cifar10(cifar_root)
    num_classes = len(CIFAR10_CLASSES)

    train_images, train_labels = _build_multilabel_arrays(
        train_x,
        train_y,
        num_classes=num_classes,
        singles_per_class=singles_per_class,
        pairs_per_combo=pairs_per_combo,
        rng=rng,
    )
    test_images, test_labels = _build_multilabel_arrays(
        test_x,
        test_y,
        num_classes=num_classes,
        singles_per_class=max(20, singles_per_class // 5),
        pairs_per_combo=test_pairs_per_combo,
        rng=rng,
    )

    order = rng.permutation(len(train_images))
    val_size = max(1, int(len(order) * val_fraction))
    val_idx = order[:val_size]
    train_idx = order[val_size:]
    train_images, val_images = train_images[train_idx], train_images[val_idx]
    train_labels, val_labels = train_labels[train_idx], train_labels[val_idx]
    client_indices = partition_label_skew(
        train_labels,
        num_clients=num_clients,
        beta=beta,
        gamma=gamma,
        seed=seed,
    )
    return MultiLabelCifarData(
        train_images=train_images,
        train_labels=train_labels,
        val_images=val_images,
        val_labels=val_labels,
        test_images=test_images,
        test_labels=test_labels,
        client_indices=client_indices,
    )


def _build_multilabel_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int,
    singles_per_class: int,
    pairs_per_combo: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    by_class = [np.flatnonzero(labels == c) for c in range(num_classes)]
    out_images: list[np.ndarray] = []
    out_labels: list[np.ndarray] = []

    for c in range(num_classes):
        chosen = rng.choice(by_class[c], size=min(singles_per_class, len(by_class[c])), replace=False)
        for idx in chosen:
            y = np.zeros(num_classes, dtype=np.float32)
            y[c] = 1.0
            out_images.append(_upscale_single(images[idx]))
            out_labels.append(y)

    for a, b in combinations(range(num_classes), 2):
        idx_a = rng.choice(by_class[a], size=pairs_per_combo, replace=True)
        idx_b = rng.choice(by_class[b], size=pairs_per_combo, replace=True)
        for ia, ib in zip(idx_a, idx_b):
            y = np.zeros(num_classes, dtype=np.float32)
            y[a] = 1.0
            y[b] = 1.0
            out_images.append(_make_canvas(images[ia], images[ib]))
            out_labels.append(y)

    order = rng.permutation(len(out_images))
    return np.stack(out_images, axis=0)[order], np.stack(out_labels, axis=0)[order]


def partition_label_skew(
    labels: np.ndarray,
    *,
    num_clients: int,
    beta: float,
    gamma: float,
    seed: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    num_classes = labels.shape[1]
    classes_per_client = max(1, int(np.ceil(gamma * num_classes)))
    class_sets: list[set[int]] = []
    for client_id in range(num_clients):
        start = (client_id * classes_per_client) % num_classes
        base = [(start + offset) % num_classes for offset in range(classes_per_client)]
        extra = rng.choice(num_classes, size=classes_per_client, replace=False).tolist()
        merged = list(dict.fromkeys(base + extra))[:classes_per_client]
        class_sets.append(set(merged))

    class_probs = np.zeros((num_classes, num_clients), dtype=np.float64)
    for class_id in range(num_classes):
        eligible = [client_id for client_id, cls in enumerate(class_sets) if class_id in cls]
        if not eligible:
            eligible = list(range(num_clients))
        class_probs[class_id, eligible] = rng.dirichlet(np.full(len(eligible), beta))

    buckets: list[list[int]] = [[] for _ in range(num_clients)]
    for idx, row in enumerate(labels):
        present = set(np.flatnonzero(row > 0.5).tolist())
        eligible = [client_id for client_id, cls in enumerate(class_sets) if present.issubset(cls)]
        if not eligible:
            eligible = [client_id for client_id, cls in enumerate(class_sets) if present & cls]
        if not eligible:
            eligible = list(range(num_clients))
        if present:
            scores = np.asarray(
                [np.mean([class_probs[class_id, client_id] for class_id in present]) for client_id in eligible],
                dtype=np.float64,
            )
        else:
            scores = np.ones(len(eligible), dtype=np.float64)
        if scores.sum() <= 0:
            scores = np.ones(len(eligible), dtype=np.float64)
        probs = scores / scores.sum()
        buckets[int(rng.choice(eligible, p=probs))].append(idx)

    all_indices = np.arange(len(labels))
    for client_id, bucket in enumerate(buckets):
        if not bucket:
            buckets[client_id].append(int(rng.choice(all_indices)))
    return [np.asarray(bucket, dtype=np.int64) for bucket in buckets]
