import argparse
import json
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from horizonforge_repro.forecasting.counterphys_affected_agent_selector import (
    CounterPhysAffectedAgentDataset,
    CounterPhysAffectedAgentSelector,
    ckpt_payload,
    compute_binary_metrics,
    heuristic_selector_logits,
)


def _move(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def _plot_history(history: List[dict], out_path: str) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row.get("train_loss", float("nan")) for row in history]
    val_loss = [row.get("val_loss", float("nan")) for row in history]
    val_f1 = [row.get("f1", float("nan")) for row in history]
    val_precision = [row.get("precision", float("nan")) for row in history]
    val_recall = [row.get("recall", float("nan")) for row in history]
    heuristic_f1 = [row.get("heuristic_f1", float("nan")) for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="train_loss")
    axes[0].plot(epochs, val_loss, marker="o", label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_f1, marker="o", label="f1")
    axes[1].plot(epochs, val_precision, marker="o", label="precision")
    axes[1].plot(epochs, val_recall, marker="o", label="recall")
    axes[1].plot(epochs, heuristic_f1, linestyle="--", label="heuristic_f1")
    axes[1].set_title("Selector Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.no_grad()
def _eval(
    model: CounterPhysAffectedAgentSelector,
    loader: DataLoader,
    *,
    device: torch.device,
    pos_weight: torch.Tensor,
    export_path: str = "",
) -> dict:
    model.eval()
    losses = []
    all_logits = []
    all_labels = []
    all_heuristic_logits = []
    exports: list[dict] = []

    for batch in loader:
        batch = _move(batch, device)
        logits = model(
            control_feats=batch["control_feats"],
            candidate_history_feats=batch["candidate_history_feats"],
            scalar_feats=batch["scalar_feats"],
        )
        labels = batch["label"].float()
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
        losses.append(float(loss.detach().cpu()))
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())
        heuristic_logits = heuristic_selector_logits(
            batch["current_distance_m"],
            batch["cv_intervention_min_distance_m"],
            batch["cv_clearance_drop_m"],
        )
        all_heuristic_logits.append(heuristic_logits.detach().cpu())

        if export_path:
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            heur_probs = torch.sigmoid(heuristic_logits).detach().cpu().numpy()
            labels_np = labels.detach().cpu().numpy()
            for i in range(len(batch["scenario_id"])):
                exports.append(
                    {
                        "scenario_id": batch["scenario_id"][i],
                        "intervention_name": batch["intervention_name"][i],
                        "target_object_id": int(batch["target_object_id"][i].cpu().item()),
                        "candidate_object_id": int(batch["candidate_object_id"][i].cpu().item()),
                        "label": float(labels_np[i]),
                        "pred_prob": float(probs[i]),
                        "heuristic_prob": float(heur_probs[i]),
                    }
                )

    logits_cat = torch.cat(all_logits, dim=0) if all_logits else torch.zeros((0,))
    labels_cat = torch.cat(all_labels, dim=0) if all_labels else torch.zeros((0,))
    heur_cat = torch.cat(all_heuristic_logits, dim=0) if all_heuristic_logits else torch.zeros((0,))
    metrics = {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        **compute_binary_metrics(logits_cat, labels_cat),
    }
    heuristic_metrics = compute_binary_metrics(heur_cat, labels_cat)
    metrics.update({f"heuristic_{k}": v for k, v in heuristic_metrics.items()})

    if export_path:
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "predictions": exports}, f, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an affected-agent selector for sparse-intervention CounterPhys annotations."
    )
    parser.add_argument("--train_jsonls", nargs="+", required=True)
    parser.add_argument("--val_jsonls", nargs="+", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_train_examples", type=int, default=None)
    parser.add_argument("--max_val_examples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train_set = CounterPhysAffectedAgentDataset(
        jsonl_paths=args.train_jsonls,
        max_examples=args.max_train_examples,
    )
    val_set = CounterPhysAffectedAgentDataset(
        jsonl_paths=args.val_jsonls,
        max_examples=args.max_val_examples,
    )
    assert len(train_set) > 0, "empty train set"
    assert len(val_set) > 0, "empty val set"

    first = train_set[0]
    model = CounterPhysAffectedAgentSelector(
        control_dim=int(first["control_feats"].shape[-1]),
        history_dim=int(first["candidate_history_feats"].shape[-1]),
        scalar_dim=int(first["scalar_feats"].shape[-1]),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )
    device = torch.device(args.device)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    num_neg = max(1, train_set.num_total - train_set.num_positive)
    num_pos = max(1, train_set.num_positive)
    pos_weight = torch.tensor([num_neg / num_pos], device=device, dtype=torch.float32)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_set.collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=val_set.collate_fn,
    )

    history = []
    best_f1 = -1.0
    best_ckpt = os.path.join(args.out_dir, "best_affected_agent_selector.pt")
    summary = {}
    try:
        for epoch in range(args.epochs):
            model.train()
            train_losses = []
            for batch in train_loader:
                batch = _move(batch, device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(
                    control_feats=batch["control_feats"],
                    candidate_history_feats=batch["candidate_history_feats"],
                    scalar_feats=batch["scalar_feats"],
                )
                loss = F.binary_cross_entropy_with_logits(logits, batch["label"].float(), pos_weight=pos_weight)
                loss.backward()
                clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            metrics = _eval(
                model,
                val_loader,
                device=device,
                pos_weight=pos_weight,
                export_path=os.path.join(args.out_dir, f"val_predictions_epoch{epoch + 1:02d}.json"),
            )
            row = {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
                **metrics,
            }
            history.append(row)
            print(json.dumps(row, ensure_ascii=False))

            payload = ckpt_payload(
                model,
                metrics=row,
                history=history,
                epoch=epoch + 1,
                control_dim=int(first["control_feats"].shape[-1]),
                history_dim=int(first["candidate_history_feats"].shape[-1]),
                scalar_dim=int(first["scalar_feats"].shape[-1]),
                hidden_dim=args.hidden_dim,
                dropout=args.dropout,
            )
            torch.save(payload, os.path.join(args.out_dir, "last_affected_agent_selector.pt"))
            if row["f1"] > best_f1:
                best_f1 = row["f1"]
                torch.save(payload, best_ckpt)

            summary = {
                "train_jsonls": [os.path.abspath(path) for path in args.train_jsonls],
                "val_jsonls": [os.path.abspath(path) for path in args.val_jsonls],
                "out_dir": os.path.abspath(args.out_dir),
                "train_size": len(train_set),
                "val_size": len(val_set),
                "train_positive_rate": train_set.num_positive / max(1, train_set.num_total),
                "val_positive_rate": val_set.num_positive / max(1, val_set.num_total),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "device": str(device),
                "best_ckpt": best_ckpt,
                "history": history,
            }
            with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            _plot_history(history, os.path.join(args.out_dir, "training_curves.png"))
    finally:
        train_set.close()
        val_set.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
