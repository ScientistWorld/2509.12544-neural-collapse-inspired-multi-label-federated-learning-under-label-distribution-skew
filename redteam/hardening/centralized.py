"""Brute-force check: centralised training (all 40,000 training composites on one
'client'), i.e. the data pooling that federated learning exists to avoid.  Same
model, optimiser, rounds (= epochs) and selection as the reference.

    python -m redteam.hardening.centralized --experiment cifar10_beta05_gamma05 --device cuda:0
Writes tmp/variants/centralized_fednca_ml/<experiment>__seed0.npz
"""
from __future__ import annotations

import sys

import numpy as np

import method.train as train


def main() -> None:
    original = train.load_partition
    train.load_partition = lambda experiment: [np.sort(np.concatenate(original(experiment)))]
    argv = sys.argv[1:]
    train.main(["--method", "fednca_ml", "--seed", "0", "--output-dir", "tmp/variants/centralized_fednca_ml", *argv])


if __name__ == "__main__":
    main()
