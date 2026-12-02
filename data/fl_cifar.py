"""Canonical federated multi-label CIFAR-10 benchmark data.

Everything a method may train on is defined here and fixed by the committed
recipes in ``data/recipes/`` (built by ``data/build_recipes.py``):

* ``load_split("train")`` -- 40,000 training composites + multi-hot labels;
* ``load_partition(experiment)`` -- the 10 clients' index sets for one experiment;
* ``load_split("val")`` -- 2,995 labelled validation composites (server-side
  validation data: model selection and the visible ``scores_train.json``);
* ``load_test_inputs()`` -- 2,995 *unlabelled* test composites (row order is
  fixed; predictions for them are scored by the hidden test).

Images are uint8 arrays of shape (N, 64, 64, 3).  The sizes of the client
datasets, the validation set and the test set are part of the benchmark, not
method settings.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
RECIPE_DIR = DATA_DIR / "recipes"
CIFAR_BIN_DIR = DATA_DIR / "downloads" / "cifar10_bin"
CACHE_DIR = DATA_DIR / "downloads" / "fl_cache"
TEST_INPUTS = DATA_DIR / "test_inputs.npz"

NUM_CLASSES = 10
CANVAS = 64
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
EXPERIMENTS = {
    "cifar10_beta05_gamma05": {"beta": 0.5, "gamma": 0.5},
    "cifar10_beta01_gamma05": {"beta": 0.1, "gamma": 0.5},
}
RECORD_BYTES = 3073


def read_cifar_bin(path: Path, with_labels: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a CIFAR-10 binary batch -> images (N, 32, 32, 3) uint8 [, labels (N,)]."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % RECORD_BYTES:
        raise ValueError(f"{path} is not a CIFAR-10 binary batch")
    raw = raw.reshape(-1, RECORD_BYTES)
    images = raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    labels = raw[:, 0].astype(np.int64) if with_labels else None
    return images, labels


def load_train_pool(root: Path | str = CIFAR_BIN_DIR) -> np.ndarray:
    """All 50,000 CIFAR-10 training images; recipe index = (batch-1)*10000 + position."""
    root = Path(root)
    return np.concatenate([read_cifar_bin(root / f"data_batch_{b}.bin")[0] for b in range(1, 6)], axis=0)


def multi_hot(label_lists: list[list[int]]) -> np.ndarray:
    out = np.zeros((len(label_lists), NUM_CLASSES), dtype=np.float32)
    for i, labs in enumerate(label_lists):
        out[i, labs] = 1.0
    return out


def compose_rows(pool: np.ndarray, rows: list, canvas: int = CANVAS) -> np.ndarray:
    """Render composites.  Each row is a list of layers [pool_index, size, x, y]
    pasted in order (later layers on top) onto a black canvas; each image is
    resized from 32x32 to size x size with bilinear interpolation."""
    import torch
    import torch.nn.functional as F

    out = np.zeros((len(rows), canvas, canvas, 3), dtype=np.uint8)
    depth = max(len(row) for row in rows)
    for layer in range(depth):
        by_size: dict[int, list[tuple[int, int, int, int]]] = {}
        for r, row in enumerate(rows):
            if layer < len(row):
                idx, size, x, y = row[layer]
                by_size.setdefault(int(size), []).append((r, int(idx), int(x), int(y)))
        for size, items in sorted(by_size.items()):
            src = torch.from_numpy(pool[[it[1] for it in items]]).permute(0, 3, 1, 2).float()
            if size != src.shape[-1]:
                src = F.interpolate(src, size=(size, size), mode="bilinear", align_corners=False)
            tiles = src.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
            for tile, (r, _, x, y) in zip(tiles, items):
                out[r, y:y + size, x:x + size] = tile
    return out


def _recipe(name: str) -> dict:
    return json.loads((RECIPE_DIR / f"{name}.json").read_text())


def load_split(name: str, cifar_bin: Path | str = CIFAR_BIN_DIR, cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 (N,64,64,3), labels float32 (N,10)) for 'train' or 'val'."""
    if name not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val' (test labels are not part of data/)")
    recipe_path = RECIPE_DIR / f"{name}.json"
    recipe = _recipe(name)
    labels = multi_hot(recipe["labels"])
    digest = hashlib.sha256(recipe_path.read_bytes()).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{name}_{digest}.npy"
    if cache and cache_path.exists():
        return np.load(cache_path, mmap_mode="r"), labels
    images = compose_rows(load_train_pool(cifar_bin), recipe["rows"])
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp.npy")
        np.save(tmp, images)
        tmp.replace(cache_path)
    return images, labels


def load_val_labels() -> np.ndarray:
    return multi_hot(_recipe("val")["labels"])


def load_partition(experiment: str) -> list[np.ndarray]:
    payload = json.loads((RECIPE_DIR / "partitions.json").read_text())
    assignment = np.frombuffer(payload["experiments"][experiment]["assignment"].encode("ascii"), dtype=np.uint8) - ord("0")
    return [np.flatnonzero(assignment == k).astype(np.int64) for k in range(payload["num_clients"])]


def load_test_inputs(path: Path | str = TEST_INPUTS) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["images"])


def prepare_all() -> None:
    """Build and cache the train/val composites (run once before parallel training)."""
    for split in ("train", "val"):
        images, labels = load_split(split)
        print(f"{split}: images {images.shape}, mean labels/image {labels.sum(1).mean():.3f}")
    print(f"test inputs: {load_test_inputs().shape}")


if __name__ == "__main__":
    prepare_all()
