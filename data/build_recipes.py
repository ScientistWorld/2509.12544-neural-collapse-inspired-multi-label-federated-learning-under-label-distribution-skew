"""Build the canonical federated multi-label CIFAR-10 benchmark recipes.

Pure Python (standard library only), so it runs anywhere.  It reads only the
label byte of each record in the CIFAR-10 *binary* training batches and writes
small JSON recipes that fully determine the benchmark:

  data/recipes/train.json       40,000 training composites (CIFAR-10 data_batch_1..4)
  data/recipes/val.json         2,995 validation composites with labels (data_batch_5)
  data/recipes/partitions.json  client class sets and per-experiment client assignment

Composite construction (64x64 black canvas, as in the paper's composite figure):
  * single-label sample: one CIFAR image resized to s x s (s in [40, 64]) at a
    random position;
  * two-label sample: two images of different classes, each resized to s in
    [32, 44], placed near opposite corners of a random diagonal (top-left /
    bottom-right or top-right / bottom-left) with small jitter, so the second
    image partly overlaps the first.  Which class is drawn first (and is
    partly occluded) is random.

Data scale follows the paper's CIFAR-10 setting: 3,100 single-label images per
class plus 200 composites for every unordered class pair (40,000 samples, each
class occurring 4,900 times).

Client partition (10 clients, class presence ratio gamma = 0.5): each client is
given a random set of ceil(gamma * C) = 5 classes (resampled until every class
pair is held by at least one client, so every training composite has an
eligible client).  For each class, client proportions are drawn from a
Dirichlet(beta) over the clients holding that class; a sample goes to one of
the clients whose class set contains all of its labels, with probability
proportional to the mean of its classes' proportions.

Usage:  python data/build_recipes.py [--cifar-bin data/downloads/cifar10_bin]
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

NUM_CLASSES = 10
CANVAS = 64
RECORD_BYTES = 3073  # 1 label byte + 32*32*3 pixel bytes

TRAIN_SINGLES_PER_CLASS = 3100
TRAIN_PAIRS_PER_COMBO = 200
EVAL_SINGLES_PER_CLASS = 232
EVAL_PAIRS_PER_COMBO = 15

NUM_CLIENTS = 10
GAMMA = 0.5
EXPERIMENTS = {
    "cifar10_beta05_gamma05": 0.5,
    "cifar10_beta01_gamma05": 0.1,
}

TRAIN_SEED = 25091001
VAL_SEED = 25091002
PARTITION_SEED = 25091003


def read_label_bytes(path: Path) -> list[int]:
    data = path.read_bytes()
    if len(data) % RECORD_BYTES:
        raise ValueError(f"{path} is not a CIFAR-10 binary batch")
    return [data[i * RECORD_BYTES] for i in range(len(data) // RECORD_BYTES)]


def sample_single_layout(rng: random.Random) -> tuple[int, int, int]:
    size = rng.randint(40, CANVAS)
    return size, rng.randint(0, CANVAS - size), rng.randint(0, CANVAS - size)


def sample_pair_layout(rng: random.Random) -> list[tuple[int, int, int]]:
    s1, s2 = rng.randint(32, 44), rng.randint(32, 44)
    orientation = rng.randint(0, 1)
    j1x, j1y, j2x, j2y = (rng.randint(0, 4) for _ in range(4))
    if orientation == 0:  # first near top-left, second near bottom-right
        first = (s1, j1x, j1y)
        second = (s2, CANVAS - s2 - j2x, CANVAS - s2 - j2y)
    else:  # first near top-right, second near bottom-left
        first = (s1, CANVAS - s1 - j1x, j1y)
        second = (s2, j2x, CANVAS - s2 - j2y)
    return [first, second]


def build_composites(
    pool_labels: dict[int, int],
    *,
    singles_per_class: int,
    pairs_per_combo: int,
    seed: int,
) -> tuple[list, list]:
    """Return (rows, labels).  A row is a list of layers [index, size, x, y]."""
    rng = random.Random(seed)
    by_class: list[list[int]] = [[] for _ in range(NUM_CLASSES)]
    for idx in sorted(pool_labels):
        by_class[pool_labels[idx]].append(idx)
    samples: list[tuple[list, list]] = []
    for c in range(NUM_CLASSES):
        if len(by_class[c]) < singles_per_class:
            raise ValueError(f"class {c} has only {len(by_class[c])} images")
        for idx in rng.sample(by_class[c], singles_per_class):
            size, x, y = sample_single_layout(rng)
            samples.append(([[idx, size, x, y]], [c]))
    for a, b in combinations(range(NUM_CLASSES), 2):
        for _ in range(pairs_per_combo):
            first, second = (a, b) if rng.random() < 0.5 else (b, a)
            idx_first = rng.choice(by_class[first])
            idx_second = rng.choice(by_class[second])
            (s1, x1, y1), (s2, x2, y2) = sample_pair_layout(rng)
            samples.append(([[idx_first, s1, x1, y1], [idx_second, s2, x2, y2]], sorted([a, b])))
    rng.shuffle(samples)
    return [row for row, _ in samples], [lab for _, lab in samples]


def sample_class_sets(rng: random.Random) -> list[list[int]]:
    per_client = max(1, int(-(-GAMMA * NUM_CLASSES // 1)))  # ceil
    all_pairs = set(combinations(range(NUM_CLASSES), 2))
    for _ in range(100000):
        sets = [sorted(rng.sample(range(NUM_CLASSES), per_client)) for _ in range(NUM_CLIENTS)]
        covered = set()
        for s in sets:
            covered.update(combinations(s, 2))
        if covered == all_pairs:
            return sets
    raise RuntimeError("could not sample covering class sets")


def dirichlet(rng: random.Random, n: int, beta: float) -> list[float]:
    draws = [rng.gammavariate(beta, 1.0) for _ in range(n)]
    total = sum(draws)
    if total <= 0:
        return [1.0 / n] * n
    return [d / total for d in draws]


def partition(labels: list[list[int]], class_sets: list[list[int]], beta: float, seed: int) -> list[int]:
    rng = random.Random(seed)
    holders = {c: [k for k, s in enumerate(class_sets) if c in s] for c in range(NUM_CLASSES)}
    props = [[0.0] * NUM_CLIENTS for _ in range(NUM_CLASSES)]
    for c in range(NUM_CLASSES):
        for k, p in zip(holders[c], dirichlet(rng, len(holders[c]), beta)):
            props[c][k] = p
    sets = [set(s) for s in class_sets]
    assignment: list[int] = []
    for present in labels:
        eligible = [k for k in range(NUM_CLIENTS) if set(present) <= sets[k]]
        if not eligible:
            raise RuntimeError(f"no client holds classes {present}")
        weights = [sum(props[c][k] for c in present) / len(present) for k in eligible]
        if sum(weights) <= 1e-12:
            weights = [1.0] * len(eligible)
        assignment.append(rng.choices(eligible, weights=weights, k=1)[0])
    # Every client keeps at least one sample: move one single-label sample of
    # one of its classes from the largest client that holds it.
    for k in range(NUM_CLIENTS):
        if k in assignment:
            continue
        counts = [assignment.count(j) for j in range(NUM_CLIENTS)]
        candidates = [
            i for i, present in enumerate(labels)
            if len(present) == 1 and present[0] in sets[k] and counts[assignment[i]] > 1
        ]
        donor = max(candidates, key=lambda i: (counts[assignment[i]], -i))
        assignment[donor] = k
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cifar-bin", default="data/downloads/cifar10_bin")
    parser.add_argument("--out-dir", default="data/recipes")
    args = parser.parse_args()
    root = Path(args.cifar_bin)
    labels: dict[int, int] = {}
    for batch in range(1, 6):
        for i, lab in enumerate(read_label_bytes(root / f"data_batch_{batch}.bin")):
            labels[(batch - 1) * 10000 + i] = lab
    train_pool = {i: c for i, c in labels.items() if i < 40000}
    val_pool = {i: c for i, c in labels.items() if i >= 40000}

    train_rows, train_labels = build_composites(
        train_pool, singles_per_class=TRAIN_SINGLES_PER_CLASS, pairs_per_combo=TRAIN_PAIRS_PER_COMBO, seed=TRAIN_SEED
    )
    val_rows, val_labels = build_composites(
        val_pool, singles_per_class=EVAL_SINGLES_PER_CLASS, pairs_per_combo=EVAL_PAIRS_PER_COMBO, seed=VAL_SEED
    )
    rng = random.Random(PARTITION_SEED)
    class_sets = sample_class_sets(rng)
    partitions = {
        "num_clients": NUM_CLIENTS,
        "gamma": GAMMA,
        "class_sets": class_sets,
        "experiments": {},
    }
    for offset, (experiment, beta) in enumerate(EXPERIMENTS.items()):
        assignment = partition(train_labels, class_sets, beta, PARTITION_SEED + 100 + offset)
        partitions["experiments"][experiment] = {
            "beta": beta,
            "gamma": GAMMA,
            "assignment": "".join(str(k) for k in assignment),
        }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"canvas": CANVAS, "num_classes": NUM_CLASSES, "image_source": "cifar10 binary train batches; index = (batch-1)*10000 + position"}
    (out / "train.json").write_text(json.dumps({**meta, "rows": train_rows, "labels": train_labels}, separators=(",", ":")))
    (out / "val.json").write_text(json.dumps({**meta, "rows": val_rows, "labels": val_labels}, separators=(",", ":")))
    (out / "partitions.json").write_text(json.dumps(partitions, separators=(",", ":")))
    print(f"train {len(train_rows)} rows, val {len(val_rows)} rows, class sets {class_sets}")
    for experiment, payload in partitions["experiments"].items():
        assignment = payload["assignment"]
        sizes = [assignment.count(str(k)) for k in range(NUM_CLIENTS)]
        print(experiment, "client sizes", sizes)


if __name__ == "__main__":
    main()
