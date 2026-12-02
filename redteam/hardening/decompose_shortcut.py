"""Shortcut check: hand-written decomposition of the synthetic composites.

Writes down the generating process instead of learning multi-label structure:
find the pasted CIFAR images with a non-black mask (one square = single label,
two squares on a diagonal = pair), crop and resize each to 32x32, and classify
each crop with a single-label ResNet-18 trained federatedly (FedAvg, same
clients/rounds/optimiser) on the single-label training composites only.  A
composite's score for class c is the max softmax probability of c over its crops.

    python -m redteam.hardening.decompose_shortcut --experiment cifar10_beta01_gamma05 --device cuda:0
Writes tmp/variants/shortcut_decompose/<experiment>__seed0.npz
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

from data.fl_cifar import load_partition, load_split, load_test_inputs
from method.train import augment, validation_metrics


def crops_of(img: np.ndarray) -> list[np.ndarray]:
    mask = img.max(axis=2) > 8
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return [img]
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    box = mask[y0:y1, x0:x1]
    if box.mean() > 0.9 and abs(h - w) <= 3:
        return [img[y0:y1, x0:x1]]
    k = 3
    tl = box[:k, :k].mean() + box[-k:, -k:].mean()  # top-left + bottom-right corners filled
    tr = box[:k, -k:].mean() + box[-k:, :k].mean()  # top-right + bottom-left corners filled
    top_cols = np.nonzero(box[:k].any(0))[0]
    bot_cols = np.nonzero(box[-k:].any(0))[0]
    if tl >= tr:  # first square top-left, second bottom-right
        left_rows = np.nonzero(box[:, :k].any(1))[0]
        right_rows = np.nonzero(box[:, -k:].any(1))[0]
        s1w, s1h = top_cols.max() + 1, left_rows.max() + 1
        s2w, s2h = w - bot_cols.min(), h - right_rows.min()
        a = img[y0:y0 + s1h, x0:x0 + s1w]
        b = img[y1 - s2h:y1, x1 - s2w:x1]
    else:  # first square top-right, second bottom-left
        right_rows = np.nonzero(box[:, -k:].any(1))[0]
        left_rows = np.nonzero(box[:, :k].any(1))[0]
        s1w, s1h = w - top_cols.min(), right_rows.max() + 1
        s2w, s2h = bot_cols.max() + 1, h - left_rows.min()
        a = img[y0:y0 + s1h, x1 - s1w:x1]
        b = img[y1 - s2h:y1, x0:x0 + s2w]
    return [c for c in (a, b) if c.shape[0] >= 8 and c.shape[1] >= 8] or [img]


def to32(crops: list[np.ndarray]) -> torch.Tensor:
    out = []
    for c in crops:
        t = torch.from_numpy(np.ascontiguousarray(c)).permute(2, 0, 1)[None].float()
        out.append(F.interpolate(t, size=(32, 32), mode="bilinear", align_corners=False, antialias=True))
    return torch.cat(out).round().clamp(0, 255).to(torch.uint8)


def decompose_all(images: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    tiles, owner = [], []
    for i, img in enumerate(images):
        cs = crops_of(np.asarray(img))
        tiles.append(to32(cs))
        owner.extend([i] * len(cs))
    return torch.cat(tiles), np.asarray(owner)


def classifier() -> nn.Module:
    net = resnet18(weights=None, num_classes=10)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    return net


@torch.no_grad()
def composite_scores(model: nn.Module, tiles: torch.Tensor, owner: np.ndarray, n: int) -> np.ndarray:
    model.eval()
    probs = []
    for s in range(0, tiles.shape[0], 1000):
        x = tiles[s:s + 1000].float().div(127.5).sub(1.0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs.append(torch.softmax(model(x).float(), dim=1))
    probs = torch.cat(probs).cpu().numpy()
    out = np.zeros((n, 10), dtype=np.float32)
    np.maximum.at(out, owner, probs)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default="tmp/variants/shortcut_decompose")
    args = parser.parse_args()
    out = Path(args.out_dir) / f"{args.experiment}__seed0.npz"
    if out.exists():
        print(f"[skip] {out}")
        return
    torch.manual_seed(0)
    dev = torch.device(args.device)
    if dev.index is not None:
        torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = False
    t0 = time.time()
    train_np, train_y = load_split("train")
    val_np, val_y = load_split("val")
    test_np = load_test_inputs()
    single = np.flatnonzero(train_y.sum(1) == 1)
    tiles = torch.cat([to32(crops_of(np.asarray(train_np[i]))[:1]) for i in single]).to(dev)
    tile_label = torch.from_numpy(train_y[single].argmax(1)).to(dev)
    pos = {int(i): j for j, i in enumerate(single)}
    clients = [torch.tensor([pos[int(i)] for i in idx if int(i) in pos], device=dev, dtype=torch.long)
               for idx in load_partition(args.experiment)]
    val_tiles, val_owner = decompose_all(val_np)
    test_tiles, test_owner = decompose_all(test_np)
    val_tiles, test_tiles = val_tiles.to(dev), test_tiles.to(dev)
    print(f"[data] singles {tiles.shape[0]} clients {[int(c.numel()) for c in clients]} "
          f"val crops {val_tiles.shape[0]} test crops {test_tiles.shape[0]} ({time.time() - t0:.0f}s)", flush=True)

    glob = classifier().to(dev).to(memory_format=torch.channels_last)
    local = copy.deepcopy(glob)
    gstate = {k: v.clone() for k, v in glob.state_dict().items()}
    fkeys = [k for k, v in gstate.items() if torch.is_floating_point(v)]
    gen = torch.Generator(device=dev)
    gen.manual_seed(7)
    best, best_state, history = -1.0, None, []
    for rnd in range(args.rounds):
        sums = [torch.zeros_like(gstate[k]) for k in fkeys]
        total = 0.0
        for idx in clients:
            if idx.numel() < 2:
                continue
            local.load_state_dict(gstate)
            local.train()
            opt = torch.optim.AdamW(local.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
            perm = idx[torch.randperm(idx.numel(), device=dev, generator=gen)]
            for s in range(0, perm.numel(), 32):
                b = perm[s:s + 32]
                if b.numel() < 2:
                    continue
                x = augment(tiles[b].float().div(127.5).sub(1.0), gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(local(x).float(), tile_label[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            st = local.state_dict()
            torch._foreach_add_(sums, [st[k].float() for k in fkeys], alpha=float(idx.numel()))
            total += float(idx.numel())
        new = dict(local.state_dict())
        for k, s in zip(fkeys, sums):
            new[k] = s / total
        gstate = {k: v.detach().clone() for k, v in new.items()}
        glob.load_state_dict(gstate)
        vs = composite_scores(glob, val_tiles, val_owner, len(val_np))
        m = validation_metrics(vs, val_y)
        history.append({"round": rnd + 1, **m})
        print(json.dumps(history[-1]), flush=True)
        if m["macro_auc"] > best:
            best, best_state = m["macro_auc"], {k: v.clone() for k, v in gstate.items()}
    glob.load_state_dict(best_state)
    vs = composite_scores(glob, val_tiles, val_owner, len(val_np))
    ts = composite_scores(glob, test_tiles, test_owner, len(test_np))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, val_score=vs, test_score=ts)
    (out.with_suffix(".json")).write_text(json.dumps(history))
    print(f"[done] {out} best val macro_auc {best:.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
