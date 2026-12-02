"""Build the hidden test set (run once by the gym builder; not needed to score).

Step 1 (pure Python, needs only the CIFAR-10 binary test batch):
    python -m eval.test.build_test_set --recipe
  writes eval/test/test_recipe.json (layouts + source indices) and
  eval/test/test_labels.json (multi-hot answers).  Both stay in eval/test/.

Step 2 (needs numpy + torch, i.e. the gym container):
    python -m eval.test.build_test_set --compose
  renders the composites with the same construction as the training data
  (data/fl_cifar.compose_rows) and writes ONLY the pixels to
  data/test_inputs.npz, which methods predict on.  No labels, layouts or
  source indices leave eval/test/.

The CIFAR-10 test batch is expected at eval/test/downloads/test_batch.bin
(gitignored) and is never placed under data/.  To fetch it:
    mkdir -p eval/test/downloads && curl -L https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
      | tar -xz -O cifar-10-batches-bin/test_batch.bin > eval/test/downloads/test_batch.bin
Scoring (eval/test/evaluate.py) needs only eval/test/test_labels.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from data.build_recipes import (
    EVAL_PAIRS_PER_COMBO,
    EVAL_SINGLES_PER_CLASS,
    build_composites,
    read_label_bytes,
)

HERE = Path(__file__).resolve().parent
TEST_SEED = 77019213
DEFAULT_TEST_BATCH = HERE / "downloads" / "test_batch.bin"
RECIPE_PATH = HERE / "test_recipe.json"
LABELS_PATH = HERE / "test_labels.json"


def build_recipe(test_batch: Path) -> None:
    labels = read_label_bytes(test_batch)
    pool = {i: c for i, c in enumerate(labels)}
    rows, row_labels = build_composites(
        pool,
        singles_per_class=EVAL_SINGLES_PER_CLASS,
        pairs_per_combo=EVAL_PAIRS_PER_COMBO,
        seed=TEST_SEED,
    )
    RECIPE_PATH.write_text(json.dumps({"canvas": 64, "rows": rows}, separators=(",", ":")))
    LABELS_PATH.write_text(json.dumps({"num_classes": 10, "labels": row_labels}, separators=(",", ":")))
    print(f"wrote {len(rows)} test rows")


def compose(test_batch: Path, out_path: Path) -> None:
    import numpy as np

    from data.fl_cifar import compose_rows, read_cifar_bin

    pool, _ = read_cifar_bin(test_batch, with_labels=False)
    rows = json.loads(RECIPE_PATH.read_text())["rows"]
    images = compose_rows(pool, rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, images=images)
    digest = hashlib.sha256(images.tobytes()).hexdigest()
    payload = json.loads(LABELS_PATH.read_text())
    payload["inputs_sha256"] = digest
    LABELS_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out_path} {images.shape} sha256={digest[:16]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recipe", action="store_true")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--test-batch", default=str(DEFAULT_TEST_BATCH))
    parser.add_argument("--out", default="data/test_inputs.npz")
    args = parser.parse_args()
    if args.recipe:
        build_recipe(Path(args.test_batch))
    if args.compose:
        compose(Path(args.test_batch), Path(args.out))


if __name__ == "__main__":
    main()
