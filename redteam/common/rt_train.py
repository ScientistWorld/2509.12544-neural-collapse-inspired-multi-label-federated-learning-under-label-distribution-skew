#!/usr/bin/env python
"""Red-team variant trainer: runs method/train.py unchanged, with its data split patched.

Extra flags (removed before method.train parses argv):
  --data-seed INT      seed of the multi-label split (default 0 = the gym's canonical split).
                       `--seed` then only drives model init, the ETF draw and batch shuffling.
  --train-pairs INT    pairs-per-combo for the training/validation data only; the test set
  --train-singles INT  stays the canonical one built with the normal CLI sizes.
  --train-on-test      SHORTCUT: append the canonical test images + labels to the clients'
                       training data (split across clients with the same label-skew rule).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import method.train as mt  # noqa: E402
from data.multilabel_cifar import partition_label_skew  # noqa: E402


def _pop(argv: list[str], name: str, default=None, flag: bool = False):
    if name not in argv:
        return default
    i = argv.index(name)
    if flag:
        del argv[i]
        return True
    value = argv[i + 1]
    del argv[i : i + 2]
    return value


def main() -> None:
    argv = sys.argv[1:]
    data_seed = int(_pop(argv, "--data-seed", "0"))
    train_pairs = _pop(argv, "--train-pairs")
    train_singles = _pop(argv, "--train-singles")
    train_on_test = bool(_pop(argv, "--train-on-test", False, flag=True))

    original = mt.make_multilabel_split

    def patched(cifar_root, **kw):
        kw = dict(kw)
        kw["seed"] = data_seed
        data = original(cifar_root, **kw)
        if train_pairs is not None or train_singles is not None:
            big_kw = dict(kw)
            if train_pairs is not None:
                big_kw["pairs_per_combo"] = int(train_pairs)
            if train_singles is not None:
                big_kw["singles_per_class"] = int(train_singles)
            big = original(cifar_root, **big_kw)
            data = dataclasses.replace(
                data,
                train_images=big.train_images,
                train_labels=big.train_labels,
                val_images=big.val_images,
                val_labels=big.val_labels,
                client_indices=big.client_indices,
            )
        if train_on_test:
            extra = partition_label_skew(
                data.test_labels,
                num_clients=kw["num_clients"],
                beta=kw["beta"],
                gamma=kw["gamma"],
                seed=data_seed,
            )
            n = len(data.train_images)
            data = dataclasses.replace(
                data,
                train_images=np.concatenate([data.train_images, data.test_images], axis=0),
                train_labels=np.concatenate([data.train_labels, data.test_labels], axis=0),
                client_indices=[
                    np.concatenate([ci, n + ei]).astype(np.int64) for ci, ei in zip(data.client_indices, extra)
                ],
            )
        print(
            f"[rt_train] data_seed={data_seed} train={len(data.train_images)} val={len(data.val_images)} "
            f"test={len(data.test_images)} clients={[len(c) for c in data.client_indices]}",
            flush=True,
        )
        return data

    mt.make_multilabel_split = patched
    sys.argv = [sys.argv[0]] + argv
    mt.main()


if __name__ == "__main__":
    main()
