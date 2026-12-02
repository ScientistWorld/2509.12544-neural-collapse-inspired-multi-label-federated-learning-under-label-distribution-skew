"""Better-result variants built from the reference's own trained models.

  ensemble : average of the three FedNCA-ML seeds' probabilities (one 'seed').
  tta      : each FedNCA-ML seed evaluated on the image and its horizontal flip.

    python -m redteam.hardening.variants [--device cuda:0]
Writes tmp/variants/fednca_ml_ensemble3/ and tmp/variants/fednca_ml_tta/.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from data.fl_cifar import EXPERIMENTS, load_split, load_test_inputs
from method.model import FedNCAML
from method.train import to_input

REF = Path(os.environ.get("HARDENING_REF_DIR", "outputs/fednca_ml"))
OUT = Path(os.environ.get("HARDENING_VARIANTS", "tmp/variants"))


@torch.no_grad()
def predict_tta(model: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, images.shape[0], 500):
        x = to_input(images[s:s + 500])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(x).float()) + torch.sigmoid(model(x.flip(-1)).float())
        out.append(p / 2)
    return torch.cat(out).cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    dev = torch.device(args.device)
    for experiment in EXPERIMENTS:
        files = [REF / f"{experiment}__seed{s}.npz" for s in range(3)]
        if all(f.exists() for f in files):
            arrays = [np.load(f) for f in files]
            dest = OUT / "fednca_ml_ensemble3" / f"{experiment}__seed0.npz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, val_score=np.mean([a["val_score"] for a in arrays], 0),
                                test_score=np.mean([a["test_score"] for a in arrays], 0))
            print("wrote", dest)
    val_x = torch.from_numpy(np.ascontiguousarray(load_split("val")[0])).to(dev)
    test_x = torch.from_numpy(load_test_inputs()).to(dev)
    for experiment in EXPERIMENTS:
        for seed in range(3):
            ckpt = REF / f"{experiment}__seed{seed}.pt"
            if not ckpt.exists():
                continue
            model = FedNCAML(etf_seed=seed).to(dev).to(memory_format=torch.channels_last)
            model.load_state_dict(torch.load(ckpt, map_location=dev))
            dest = OUT / "fednca_ml_tta" / f"{experiment}__seed{seed}.npz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, val_score=predict_tta(model, val_x), test_score=predict_tta(model, test_x))
            print("wrote", dest)


if __name__ == "__main__":
    main()
