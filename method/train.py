from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

from data.multilabel_cifar import ArrayDataset, make_multilabel_split
from method.model import FedAvgMultiLabel, FedNCAML, fednca_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedNCA-ML reproduction on multi-label CIFAR-10")
    parser.add_argument("--method", choices=["fednca_ml", "fedavg", "fednca_no_reg"], default="fednca_ml")
    parser.add_argument("--experiment", default="cifar10_beta05_gamma05")
    parser.add_argument("--cifar-root", default="data/downloads/cifar-10")
    parser.add_argument("--output-dir", default="outputs/fednca_ml")
    parser.add_argument("--init-checkpoint", default=None, help="Optional model state_dict checkpoint to resume global FL training from.")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--pairs-per-combo", type=int, default=80)
    parser.add_argument("--singles-per-class", type=int, default=250)
    parser.add_argument("--test-pairs-per-combo", type=int, default=25)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--lambda-neg", type=float, default=1.0)
    parser.add_argument("--lambda-pos", type=float, default=1.0)
    parser.add_argument(
        "--aggregation",
        choices=["weighted", "uniform"],
        default="weighted",
        help="Server aggregation rule. FedAvg baselines use sample-weighted averaging; Algorithm 1 for FedNCA-ML uses uniform client averaging.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["macro_auc", "macro_f1", "micro_auc", "label_accuracy"],
        default="macro_auc",
        help="Validation metric used to choose the saved checkpoint.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name: str, embed_dim: int) -> torch.nn.Module:
    if name == "fedavg":
        return FedAvgMultiLabel(embed_dim=embed_dim)
    return FedNCAML(embed_dim=embed_dim)


def average_states(
    states: list[dict[str, torch.Tensor]],
    weights: list[int],
    aggregation: str,
) -> dict[str, torch.Tensor]:
    if aggregation == "uniform":
        coeffs = [1.0 / len(states)] * len(states)
    else:
        total = float(sum(weights))
        coeffs = [weight / total for weight in weights]
    averaged = {}
    for key in states[0]:
        if not torch.is_floating_point(states[0][key]):
            averaged[key] = states[0][key].clone()
            continue
        value = states[0][key].detach().float() * coeffs[0]
        for state, coeff in zip(states[1:], coeffs[1:]):
            value = value + state[key].detach().float() * coeff
        averaged[key] = value
    return averaged


def train_client(
    global_model: torch.nn.Module,
    dataset: ArrayDataset,
    indices: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], float]:
    model = copy.deepcopy(global_model).to(device)
    model.train()
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=args.batch_size, shuffle=True, num_workers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    losses = []
    for _ in range(args.local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if args.method == "fedavg":
                logits = model(x)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            else:
                logits, features, _ = model(x, return_features=True)
                lambda_neg = 0.0 if args.method == "fednca_no_reg" else args.lambda_neg
                lambda_pos = 0.0 if args.method == "fednca_no_reg" else args.lambda_pos
                loss, _ = fednca_loss(
                    logits,
                    y,
                    features,
                    model.etf,
                    lambda_neg=lambda_neg,
                    lambda_pos=lambda_pos,
                )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, float(np.mean(losses))


@torch.no_grad()
def predict(model: torch.nn.Module, dataset: ArrayDataset, device: torch.device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0)


def validation_metrics(y_score: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(np.float32)
    out = {
        "label_accuracy": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0) * 100.0),
    }
    try:
        out["macro_auc"] = float(roc_auc_score(y_true, y_score, average="macro") * 100.0)
        out["micro_auc"] = float(roc_auc_score(y_true, y_score, average="micro") * 100.0)
    except ValueError:
        out["macro_auc"] = 0.0
        out["micro_auc"] = 0.0
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = make_multilabel_split(
        Path(args.cifar_root),
        seed=args.seed,
        pairs_per_combo=args.pairs_per_combo,
        singles_per_class=args.singles_per_class,
        test_pairs_per_combo=args.test_pairs_per_combo,
        val_fraction=args.val_fraction,
        num_clients=args.clients,
        beta=args.beta,
        gamma=args.gamma,
    )
    train_dataset = ArrayDataset(data.train_images, data.train_labels)
    val_dataset = ArrayDataset(data.val_images, data.val_labels)
    test_dataset = ArrayDataset(data.test_images, data.test_labels)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.method, args.embed_dim).to(device)
    history = []
    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint)
        val_probs, val_labels = predict(model, val_dataset, device, args.batch_size)
        metrics = validation_metrics(val_probs, val_labels)
        best_val = metrics[args.selection_metric]
        best_state = copy.deepcopy(model.state_dict())
        history.append(
            {
                "round": 0,
                "train_loss": None,
                "selection_metric": args.selection_metric,
                "selection_score": best_val,
                "init_checkpoint": args.init_checkpoint,
                **{f"val_{key}": value for key, value in metrics.items()},
            }
        )
        print(json.dumps(history[-1]), flush=True)

    for round_id in range(args.rounds):
        states, weights, losses = [], [], []
        for indices in data.client_indices:
            state, loss = train_client(model, train_dataset, indices, args, device)
            states.append(state)
            weights.append(len(indices))
            losses.append(loss)
        model.load_state_dict(average_states(states, weights, args.aggregation))
        val_probs, val_labels = predict(model, val_dataset, device, args.batch_size)
        metrics = validation_metrics(val_probs, val_labels)
        val_score = metrics[args.selection_metric]
        if val_score > best_val:
            best_val = val_score
            best_state = copy.deepcopy(model.state_dict())
        history.append(
            {
                "round": round_id + 1,
                "train_loss": float(np.mean(losses)),
                "selection_metric": args.selection_metric,
                "selection_score": val_score,
                **{f"val_{key}": value for key, value in metrics.items()},
            }
        )
        print(json.dumps(history[-1]), flush=True)

    model.load_state_dict(best_state)
    test_probs, test_labels = predict(model, test_dataset, device, args.batch_size)
    artifact = out / f"{args.experiment}__{args.method}.npz"
    torch.save(best_state, out / f"{args.experiment}__{args.method}.pt")
    np.savez_compressed(
        artifact,
        y_true=test_labels.astype(np.float32),
        y_score=test_probs.astype(np.float32),
        experiment=np.asarray(args.experiment),
        method=np.asarray(args.method),
    )
    (out / f"{args.experiment}__{args.method}.json").write_text(
        json.dumps({"args": vars(args), "history": history, "artifact": str(artifact)}, indent=2)
    )
    print(f"wrote {artifact}")


if __name__ == "__main__":
    main()
