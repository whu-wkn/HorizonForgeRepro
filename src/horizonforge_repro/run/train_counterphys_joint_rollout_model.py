import argparse
import json
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from horizonforge_repro.forecasting.counterphys_joint_scene_model import (
    compute_joint_scene_metrics,
    export_scene_prediction_rows,
)
from horizonforge_repro.forecasting.counterphys_joint_rollout_model import (
    CounterPhysJointRolloutDataset,
    CounterPhysJointRolloutModel,
    compute_rollout_loss,
    rollout_ckpt_payload,
)


def _move(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


@torch.no_grad()
def _eval(
    model: CounterPhysJointRolloutModel,
    loader: DataLoader,
    device: torch.device,
    export_path: str = "",
) -> dict:
    model.eval()
    losses: List[float] = []
    all_pred = []
    all_gt = []
    all_cv = []
    all_mask = []
    exports: List[dict] = []
    for batch in loader:
        batch = _move(batch, device)
        pred_xy = model(
            target_future_feats=batch["target_future_feats"],
            target_future_xy=batch["target_future_xy"],
            neighbor_history_feats=batch["neighbor_history_feats"],
            neighbor_mask=batch["neighbor_mask"],
        )
        loss = compute_rollout_loss(
            pred_xy=pred_xy,
            gt_xy=batch["neighbor_future_xy"],
            target_future_xy=batch["target_future_xy"],
            neighbor_mask=batch["neighbor_mask"],
            min_target_dist_m=batch["min_target_dist_m"],
        )
        losses.append(float(loss.detach().cpu()))
        all_pred.append(pred_xy.detach().cpu())
        all_gt.append(batch["neighbor_future_xy"].detach().cpu())
        all_cv.append(batch["neighbor_cv_future_xy"].detach().cpu())
        all_mask.append(batch["neighbor_mask"].detach().cpu())
        exports.extend(export_scene_prediction_rows(batch, pred_xy))

    pred_cat = torch.cat(all_pred, dim=0)
    gt_cat = torch.cat(all_gt, dim=0)
    cv_cat = torch.cat(all_cv, dim=0)
    mask_cat = torch.cat(all_mask, dim=0)
    metrics = {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        **compute_joint_scene_metrics(pred_cat, gt_cat, cv_cat, mask_cat),
    }
    if export_path:
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "predictions": exports}, f, indent=2)
    return metrics


def _plot_history(history: List[dict], out_path: str) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row.get("train_loss", float("nan")) for row in history]
    val_loss = [row.get("val_loss", float("nan")) for row in history]
    ade = [row.get("ADE", float("nan")) for row in history]
    fde = [row.get("FDE", float("nan")) for row in history]
    cv_ade = [row.get("CV_ADE", float("nan")) for row in history]
    cv_fde = [row.get("CV_FDE", float("nan")) for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="train_loss")
    axes[0].plot(epochs, val_loss, marker="o", label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, ade, marker="o", label="ADE")
    axes[1].plot(epochs, fde, marker="o", label="FDE")
    axes[1].plot(epochs, cv_ade, linestyle="--", label="CV_ADE")
    axes[1].plot(epochs, cv_fde, linestyle="--", label="CV_FDE")
    axes[1].set_title("Forecast Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a stronger scene-level autoregressive joint rollout model for CounterPhys."
    )
    parser.add_argument("--samples_jsons", nargs="+", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_neighbors", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--residual_scale", type=float, default=0.75)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_forcing_start", type=float, default=0.9)
    parser.add_argument("--teacher_forcing_end", type=float, default=0.4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train_set = CounterPhysJointRolloutDataset(
        samples_jsons=args.samples_jsons,
        split="train",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_neighbors=args.max_neighbors,
        max_samples=args.max_train_samples,
    )
    val_set = CounterPhysJointRolloutDataset(
        samples_jsons=args.samples_jsons,
        split="val",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_neighbors=args.max_neighbors,
        max_samples=args.max_val_samples,
    )
    assert len(train_set) > 0, "empty train set"
    first = train_set[0]
    history_frames = int(first["neighbor_history_feats"].shape[1])
    future_frames = int(first["target_future_feats"].shape[0])
    model = CounterPhysJointRolloutModel(
        history_frames=history_frames,
        future_frames=future_frames,
        feature_dim=int(first["target_future_feats"].shape[-1]),
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        residual_scale=args.residual_scale,
    )
    device = torch.device(args.device)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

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
    best_fde = float("inf")
    best_ckpt = os.path.join(args.out_dir, "best_joint_rollout_model.pt")
    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        tf_ratio = args.teacher_forcing_start + (
            (args.teacher_forcing_end - args.teacher_forcing_start)
            * (epoch / max(args.epochs - 1, 1))
        )
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred_xy = model(
                target_future_feats=batch["target_future_feats"],
                target_future_xy=batch["target_future_xy"],
                neighbor_history_feats=batch["neighbor_history_feats"],
                neighbor_mask=batch["neighbor_mask"],
                gt_future_xy=batch["neighbor_future_xy"],
                teacher_forcing_ratio=float(tf_ratio),
            )
            loss = compute_rollout_loss(
                pred_xy=pred_xy,
                gt_xy=batch["neighbor_future_xy"],
                target_future_xy=batch["target_future_xy"],
                neighbor_mask=batch["neighbor_mask"],
                min_target_dist_m=batch["min_target_dist_m"],
            )
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        metrics = _eval(
            model,
            val_loader,
            device=device,
            export_path=os.path.join(
                args.out_dir, f"val_predictions_epoch{epoch + 1:02d}.json"
            ),
        )
        row = {
            "epoch": epoch + 1,
            "teacher_forcing_ratio": float(tf_ratio),
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

        payload = rollout_ckpt_payload(
            model,
            metrics=row,
            history=history,
            epoch=epoch + 1,
            max_neighbors=args.max_neighbors,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout,
            residual_scale=args.residual_scale,
        )
        torch.save(payload, os.path.join(args.out_dir, "last_joint_rollout_model.pt"))
        if metrics["FDE"] < best_fde:
            best_fde = metrics["FDE"]
            torch.save(payload, best_ckpt)

        summary = {
            "samples_jsons": [os.path.abspath(path) for path in args.samples_jsons],
            "out_dir": os.path.abspath(args.out_dir),
            "train_size": len(train_set),
            "val_size": len(val_set),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_neighbors": args.max_neighbors,
            "device": str(device),
            "best_ckpt": best_ckpt,
            "history": history,
        }
        with open(
            os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(summary, f, indent=2)
        _plot_history(history, os.path.join(args.out_dir, "training_curves.png"))

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
