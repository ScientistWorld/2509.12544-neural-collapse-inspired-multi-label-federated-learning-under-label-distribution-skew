"""Federated training on the canonical multi-label CIFAR-10 benchmark.

Methods
  fednca_ml      FedNCA-ML (LADM + fixed ETF + L_BCE + L_Neg + L_Pos), uniform 1/K aggregation (Alg. 1)
  fednca_no_reg  the same model without the two regularisers (ablation)
  fedavg         ResNet-18 + linear head, BCE, sample-weighted FedAvg aggregation

Protocol (paper Sec. 5.2): 10 clients, full participation, 100 rounds, 1 local
epoch, batch 32, AdamW lr 1e-4 weight decay 0.01, model selected by validation
performance (macro-AUC).  Every method uses the same standard augmentation
(random 4-px translation + horizontal flip of the 64x64 composite).

Writes outputs/<method>/<experiment>__seed<k>.npz with
  val_score   (2995, 10) probabilities for data/recipes/val.json rows
  test_score  (2995, 10) probabilities for data/test_inputs.npz rows
plus a .json history and a .pt state dict of the selected model.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from data.fl_cifar import EXPERIMENTS, load_partition, load_split, load_test_inputs
from method.model import FedAvgMultiLabel, FedNCAML, fednca_loss

DEFAULT_AGGREGATION = {"fednca_ml": "uniform", "fednca_no_reg": "uniform", "fedavg": "weighted"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", choices=sorted(DEFAULT_AGGREGATION), default="fednca_ml")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default=None, help="default: outputs/<method>")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-neg", type=float, default=1.0)
    parser.add_argument("--lambda-pos", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.3)
    parser.add_argument("--aggregation", choices=["uniform", "weighted"], default=None)
    parser.add_argument("--augment", choices=["standard", "none"], default="standard")
    parser.add_argument("--selection-metric", choices=["macro_auc", "macro_f1", "micro_auc"], default="macro_auc")
    parser.add_argument("--snapshot-round", type=int, default=0,
                        help="also save predictions of the model selected within the first N rounds (0 = off)")
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--alt-selection", choices=["", "macro_auc", "macro_f1", "micro_auc", "micro_f1"], default="",
                        help="also save predictions of the round that is best on this validation metric")
    parser.add_argument("--alt-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stop-after-round", type=int, default=0, help=argparse.SUPPRESS)  # crash simulation (tests resume)
    args = parser.parse_args(argv)
    if args.aggregation is None:
        args.aggregation = DEFAULT_AGGREGATION[args.method]
    if args.output_dir is None:
        args.output_dir = f"outputs/{args.method}"
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(method: str, seed: int) -> torch.nn.Module:
    if method == "fedavg":
        return FedAvgMultiLabel()
    return FedNCAML(etf_seed=seed)


def to_input(batch_u8: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC -> float NCHW in [-1, 1] (channels_last memory)."""
    return batch_u8.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


def augment(x: torch.Tensor, gen: torch.Generator, pad: int = 4) -> torch.Tensor:
    """Random translation (zero/black padding) + horizontal flip, per sample."""
    batch, _, height, width = x.shape
    dev = x.device
    padded = F.pad(x, (pad, pad, pad, pad), value=-1.0)
    off_y = torch.randint(0, 2 * pad + 1, (batch,), device=dev, generator=gen)
    off_x = torch.randint(0, 2 * pad + 1, (batch,), device=dev, generator=gen)
    rows = off_y[:, None] + torch.arange(height, device=dev)[None, :]
    cols = off_x[:, None] + torch.arange(width, device=dev)[None, :]
    flip = torch.rand(batch, device=dev, generator=gen) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    idx_b = torch.arange(batch, device=dev)[:, None, None]
    out = padded[idx_b, :, rows[:, :, None], cols[:, None, :]]  # (B, H, W, C)
    return out.permute(0, 3, 1, 2)


@torch.no_grad()
def predict(model: torch.nn.Module, images: torch.Tensor, amp: bool, chunk: int = 500) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, images.shape[0], chunk):
        x = to_input(images[start:start + chunk])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        probs.append(torch.sigmoid(logits.float()))
    return torch.cat(probs).cpu().numpy().astype(np.float32)


def validation_metrics(y_score: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(np.int64)
    class_auc = [roc_auc_score(y_true[:, c], y_score[:, c]) for c in range(y_true.shape[1])]
    return {
        "macro_auc": float(100 * np.mean(class_auc)),
        "micro_auc": float(100 * roc_auc_score(y_true.ravel(), y_score.ravel())),
        "macro_f1": float(100 * f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(100 * f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "mean_pred_labels": float(y_pred.sum(1).mean()),
    }


def float_keys(state: dict[str, torch.Tensor]) -> list[str]:
    return [k for k, v in state.items() if torch.is_floating_point(v)]


def save_npz(path: Path, val_score: np.ndarray, test_score: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, val_score=val_score, test_score=test_score, meta=np.asarray(json.dumps(meta)))
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    stem = f"{args.experiment}__seed{args.seed}"
    artifact = out_dir / f"{stem}.npz"
    if artifact.exists() and not args.force:
        print(f"[skip] {artifact} exists")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / ".resume" / f"{stem}.pt"
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.index is not None:
        torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False  # algorithm choice must not depend on timing / machine load
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = args.amp == "bf16"

    t0 = time.time()
    train_np, train_labels_np = load_split("train")
    val_np, val_labels_np = load_split("val")
    test_np = load_test_inputs()
    train_x = torch.from_numpy(np.array(train_np)).to(device)
    train_y = torch.from_numpy(train_labels_np).to(device)
    val_x = torch.from_numpy(np.array(val_np)).to(device)
    test_x = torch.from_numpy(test_np).to(device)
    clients = [torch.from_numpy(idx).to(device) for idx in load_partition(args.experiment)]
    sizes = [int(c.numel()) for c in clients]
    print(f"[data] train {tuple(train_x.shape)} val {tuple(val_x.shape)} test {tuple(test_x.shape)} "
          f"clients {sizes} ({time.time() - t0:.1f}s)", flush=True)

    global_model = build_model(args.method, args.seed).to(device).to(memory_format=torch.channels_last)
    client_model = build_model(args.method, args.seed).to(device).to(memory_format=torch.channels_last)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
    fkeys = float_keys(global_state)
    gen = torch.Generator(device=device)
    gen.manual_seed(1000003 * (args.seed + 1))
    use_regs = args.method == "fednca_ml"
    lambda_neg = args.lambda_neg if use_regs else 0.0
    lambda_pos = args.lambda_pos if use_regs else 0.0

    start_round, best_val, best_round = 0, -1.0, 0
    best_state = {k: v.clone() for k, v in global_state.items()}
    history: list[dict] = []
    snapshot = None
    alt_best, alt_round, alt_state = -1.0, 0, None
    if resume_path.exists() and not args.force:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        global_state = ckpt["global_state"]
        best_state = ckpt["best_state"]
        best_val, best_round, start_round = ckpt["best_val"], ckpt["best_round"], ckpt["round"]
        history = ckpt["history"]
        snapshot = ckpt.get("snapshot")
        alt_best, alt_round, alt_state = ckpt.get("alt_best", -1.0), ckpt.get("alt_round", 0), ckpt.get("alt_state")
        gen.set_state(ckpt["gen_state"].cpu() if hasattr(ckpt["gen_state"], "cpu") else ckpt["gen_state"])
        print(f"[resume] from round {start_round}", flush=True)

    for round_id in range(start_round, args.rounds):
        r0 = time.time()
        sums = [torch.zeros_like(global_state[k], dtype=torch.float32) for k in fkeys]
        total_weight = 0.0
        loss_sum = torch.zeros((), device=device)
        steps = 0
        for idx in clients:
            client_model.load_state_dict(global_state)
            client_model.train()
            optimizer = torch.optim.AdamW(client_model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
            for _ in range(args.local_epochs):
                perm = idx[torch.randperm(idx.numel(), device=device, generator=gen)]
                for start in range(0, perm.numel(), args.batch_size):
                    bidx = perm[start:start + args.batch_size]
                    if bidx.numel() < 2:  # BatchNorm needs >1 sample in train mode
                        continue
                    x = to_input(train_x[bidx])
                    if args.augment == "standard":
                        x = augment(x, gen)
                    y = train_y[bidx]
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        if args.method == "fedavg":
                            logits = client_model(x)
                            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
                        else:
                            logits, features = client_model(x, return_features=True)
                    if args.method != "fedavg":
                        loss = fednca_loss(logits.float(), y, features.float(), client_model.etf.float(),
                                           lambda_neg=lambda_neg, lambda_pos=lambda_pos, tau=args.tau)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.detach()
                    steps += 1
            weight = 1.0 if args.aggregation == "uniform" else float(idx.numel())
            client_state = client_model.state_dict()
            torch._foreach_add_(sums, [client_state[k].float() for k in fkeys], alpha=weight)
            total_weight += weight
        new_state = dict(client_model.state_dict())
        for k, s in zip(fkeys, sums):
            new_state[k] = (s / total_weight).to(global_state[k].dtype)
        global_state = {k: v.detach().clone() for k, v in new_state.items()}
        global_model.load_state_dict(global_state)

        val_probs = predict(global_model, val_x, amp)
        metrics = validation_metrics(val_probs, val_labels_np)
        score = metrics[args.selection_metric]
        if score > best_val:
            best_val, best_round = score, round_id + 1
            best_state = {k: v.clone() for k, v in global_state.items()}
        if args.alt_selection and metrics[args.alt_selection] > alt_best:
            alt_best, alt_round = metrics[args.alt_selection], round_id + 1
            alt_state = {k: v.clone() for k, v in global_state.items()}
        history.append({
            "round": round_id + 1,
            "train_loss": float(loss_sum.item() / max(1, steps)),
            "seconds": round(time.time() - r0, 2),
            **{f"val_{k}": v for k, v in metrics.items()},
        })
        print(json.dumps(history[-1]), flush=True)

        if args.snapshot_round and round_id + 1 == args.snapshot_round:
            global_model.load_state_dict(best_state)
            snapshot = {
                "val": predict(global_model, val_x, amp),
                "test": predict(global_model, test_x, amp),
                "best_round": best_round,
            }
            global_model.load_state_dict(global_state)
        if (round_id + 1) % 5 == 0 and round_id + 1 < args.rounds:
            resume_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "round": round_id + 1, "global_state": global_state, "best_state": best_state,
                "best_val": best_val, "best_round": best_round, "history": history,
                "gen_state": gen.get_state(), "snapshot": snapshot,
                "alt_best": alt_best, "alt_round": alt_round, "alt_state": alt_state,
            }, resume_path.with_suffix(".tmp"))
            resume_path.with_suffix(".tmp").replace(resume_path)
        if args.stop_after_round and round_id + 1 == args.stop_after_round:
            raise SystemExit(3)

    global_model.load_state_dict(best_state)
    val_score = predict(global_model, val_x, amp)
    test_score = predict(global_model, test_x, amp)
    meta = {k: v for k, v in vars(args).items()}
    meta.update({"best_round": best_round, "best_val": best_val})
    torch.save({k: v.cpu() for k, v in best_state.items()}, out_dir / f"{stem}.pt")
    (out_dir / f"{stem}.json").write_text(json.dumps({"args": meta, "history": history}, indent=1))
    if snapshot is not None:
        snap_dir = Path(args.snapshot_dir or f"tmp/variants/{args.method}_r{args.snapshot_round}")
        save_npz(snap_dir / f"{stem}.npz", snapshot["val"], snapshot["test"],
                 {"snapshot_round": args.snapshot_round, "best_round": snapshot["best_round"]})
    if alt_state is not None:
        global_model.load_state_dict(alt_state)
        alt_dir = Path(args.alt_dir or f"tmp/variants/{args.method}_sel_{args.alt_selection}")
        save_npz(alt_dir / f"{stem}.npz", predict(global_model, val_x, amp), predict(global_model, test_x, amp),
                 {"alt_selection": args.alt_selection, "round": alt_round})
    save_npz(artifact, val_score, test_score, meta)
    if resume_path.exists():
        resume_path.unlink()
    final = validation_metrics(val_score, val_labels_np)
    print(f"[done] {artifact} best_round={best_round} val={json.dumps(final)} total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
