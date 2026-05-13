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

from horizonforge_repro.forecasting.counterphys_joint_scene_model import (
    CounterPhysJointSceneDataset,
    CounterPhysJointSceneModel,
    ckpt_payload,
    compute_joint_scene_metrics,
    export_scene_prediction_rows,
)


def _move(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def _masked_smooth_l1(
    pred_xy: torch.Tensor,
    gt_xy: torch.Tensor,
    neighbor_mask: torch.Tensor,
    neighbor_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    per_step = F.smooth_l1_loss(pred_xy, gt_xy, reduction="none").mean(dim=-1)
    per_agent = per_step.mean(dim=-1)
    weights = neighbor_mask.float()
    if neighbor_weights is not None:
        weights = weights * neighbor_weights.float()
    return (per_agent * weights).sum() / weights.sum().clamp_min(1.0)


def _build_agent_weights(
    batch: dict,
    *,
    affected_weight: float,
    changed_weight: float,
) -> torch.Tensor | None:
    weights = None
    if "neighbor_affected_mask" in batch and float(affected_weight) != 1.0:
        weights = torch.ones_like(batch["neighbor_mask"], dtype=torch.float32)
        weights = torch.where(
            batch["neighbor_affected_mask"].bool(),
            torch.full_like(weights, float(affected_weight)),
            weights,
        )
    if "neighbor_changed_mask" in batch and float(changed_weight) != 1.0:
        if weights is None:
            weights = torch.ones_like(batch["neighbor_mask"], dtype=torch.float32)
        weights = torch.where(
            batch["neighbor_changed_mask"].bool(),
            torch.full_like(weights, float(changed_weight)),
            weights,
        )
    return weights


def _subset_metrics(
    pred_xy: torch.Tensor,
    gt_xy: torch.Tensor,
    cv_xy: torch.Tensor,
    subset_mask: torch.Tensor,
    prefix: str,
) -> dict:
    subset_mask = subset_mask.bool()
    if not torch.any(subset_mask):
        return {}

    def _masked_scores(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = torch.norm(a - b, dim=-1)
        ade = diff.mean(dim=-1)
        fde = diff[:, :, -1]
        return ade[subset_mask], fde[subset_mask]

    ade, fde = _masked_scores(pred_xy, gt_xy)
    cv_ade, cv_fde = _masked_scores(cv_xy, gt_xy)
    return {
        f"{prefix}_count": int(subset_mask.sum().item()),
        f"{prefix}_ADE": float(ade.mean().item()),
        f"{prefix}_FDE": float(fde.mean().item()),
        f"{prefix}_CV_ADE": float(cv_ade.mean().item()),
        f"{prefix}_CV_FDE": float(cv_fde.mean().item()),
    }


def _oracle_gate_predictions(
    pred_xy: torch.Tensor,
    fallback_xy: torch.Tensor,
    gate_mask: torch.Tensor,
) -> torch.Tensor:
    gate_mask = gate_mask.bool().unsqueeze(-1).unsqueeze(-1)
    return torch.where(gate_mask, pred_xy, fallback_xy)


@torch.no_grad()
def _eval(
    model: CounterPhysJointSceneModel,
    loader: DataLoader,
    device: torch.device,
    export_path: str = "",
    affected_weight: float = 1.0,
    changed_weight: float = 1.0,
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
            neighbor_cv_future_xy=batch["neighbor_cv_future_xy"],
            neighbor_mask=batch["neighbor_mask"],
        )
        agent_weights = _build_agent_weights(
            batch,
            affected_weight=affected_weight,
            changed_weight=changed_weight,
        )
        loss = _masked_smooth_l1(
            pred_xy,
            batch["neighbor_future_xy"],
            batch["neighbor_mask"],
            neighbor_weights=agent_weights,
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
    if "neighbor_affected_mask" in loader.dataset[0]:
        # Rebuild subset masks from concatenated tensors collected in exports loop inputs.
        affected_masks = []
        changed_masks = []
        unchanged_masks = []
        for batch in loader:
            batch = _move(batch, device)
            affected = batch.get("neighbor_affected_mask", torch.zeros_like(batch["neighbor_mask"])).detach().cpu().bool()
            changed = batch.get("neighbor_changed_mask", torch.zeros_like(batch["neighbor_mask"])).detach().cpu().bool()
            valid = batch["neighbor_mask"].detach().cpu().bool()
            affected_masks.append(affected & valid)
            changed_masks.append(changed & valid)
            unchanged_masks.append((~changed) & valid)
        affected_mask_cat = torch.cat(affected_masks, dim=0)
        changed_mask_cat = torch.cat(changed_masks, dim=0)
        unchanged_mask_cat = torch.cat(unchanged_masks, dim=0)
        metrics.update(_subset_metrics(pred_cat, gt_cat, cv_cat, affected_mask_cat, "affected"))
        metrics.update(_subset_metrics(pred_cat, gt_cat, cv_cat, changed_mask_cat, "changed"))
        metrics.update(_subset_metrics(pred_cat, gt_cat, cv_cat, unchanged_mask_cat, "unchanged"))
        oracle_gate_pred_cat = _oracle_gate_predictions(pred_cat, cv_cat, changed_mask_cat)
        oracle_gate_metrics = compute_joint_scene_metrics(oracle_gate_pred_cat, gt_cat, cv_cat, mask_cat)
        metrics.update({f"oracle_gate_{k}": v for k, v in oracle_gate_metrics.items() if not k.startswith("CV_")})
        metrics.update(_subset_metrics(oracle_gate_pred_cat, gt_cat, cv_cat, changed_mask_cat, "oracle_gate_changed"))
        metrics.update(_subset_metrics(oracle_gate_pred_cat, gt_cat, cv_cat, unchanged_mask_cat, "oracle_gate_unchanged"))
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
    parser = argparse.ArgumentParser(description="Train a scene-level conditional joint interaction model for CounterPhys.")
    parser.add_argument("--samples_jsons", nargs="+", default=None)
    parser.add_argument("--train_jsonls", nargs="+", default=None)
    parser.add_argument("--val_jsonls", nargs="+", default=None)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_neighbors", type=int, default=8)
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--affected_weight", type=float, default=1.0)
    parser.add_argument("--changed_weight", type=float, default=1.0)
    parser.add_argument("--init_ckpt", default="")
    parser.add_argument("--resume_history", action="store_true")
    args = parser.parse_args()

    has_samples = bool(args.samples_jsons)
    has_explicit_split = bool(args.train_jsonls) and bool(args.val_jsonls)
    if has_samples == has_explicit_split:
        raise ValueError("provide either --samples_jsons or both --train_jsonls and --val_jsonls")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    if has_explicit_split:
        train_set = CounterPhysJointSceneDataset(
            samples_jsons=args.train_jsonls,
            split="all",
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_neighbors=args.max_neighbors,
            max_samples=args.max_train_samples,
        )
        val_set = CounterPhysJointSceneDataset(
            samples_jsons=args.val_jsonls,
            split="all",
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_neighbors=args.max_neighbors,
            max_samples=args.max_val_samples,
        )
        summary_samples = [os.path.abspath(path) for path in (args.train_jsonls + args.val_jsonls)]
    else:
        train_set = CounterPhysJointSceneDataset(
            samples_jsons=args.samples_jsons,
            split="train",
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_neighbors=args.max_neighbors,
            max_samples=args.max_train_samples,
        )
        val_set = CounterPhysJointSceneDataset(
            samples_jsons=args.samples_jsons,
            split="val",
            val_ratio=args.val_ratio,
            seed=args.seed,
            max_neighbors=args.max_neighbors,
            max_samples=args.max_val_samples,
        )
        summary_samples = [os.path.abspath(path) for path in args.samples_jsons]
    assert len(train_set) > 0, "empty train set"
    first = train_set[0]
    history_frames = int(first["neighbor_history_feats"].shape[1])
    future_frames = int(first["target_future_feats"].shape[0])
    ckpt = None
    ckpt_history = []
    start_epoch = 0
    hidden_dim = int(args.hidden_dim)
    num_heads = int(args.num_heads)
    num_layers = int(args.num_layers)
    dropout = float(args.dropout)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        hidden_dim = int(ckpt.get("hidden_dim", hidden_dim))
        num_heads = int(ckpt.get("num_heads", num_heads))
        num_layers = int(ckpt.get("num_layers", num_layers))
        dropout = float(ckpt.get("dropout", dropout))
        if args.resume_history:
            ckpt_history = list(ckpt.get("history", []))
            start_epoch = int(ckpt.get("epoch", len(ckpt_history)))

    model = CounterPhysJointSceneModel(
        history_frames=history_frames,
        future_frames=future_frames,
        feature_dim=int(first["target_future_feats"].shape[-1]),
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    )
    device = torch.device(args.device)
    model = model.to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["state_dict"], strict=True)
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

    history = list(ckpt_history)
    best_fde = min((float(row["FDE"]) for row in history), default=float("inf"))
    best_ckpt = os.path.join(args.out_dir, "best_joint_scene_model.pt")
    for epoch_idx in range(args.epochs):
        epoch = start_epoch + epoch_idx
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred_xy = model(
                target_future_feats=batch["target_future_feats"],
                target_future_xy=batch["target_future_xy"],
                neighbor_history_feats=batch["neighbor_history_feats"],
                neighbor_cv_future_xy=batch["neighbor_cv_future_xy"],
                neighbor_mask=batch["neighbor_mask"],
            )
            agent_weights = _build_agent_weights(
                batch,
                affected_weight=args.affected_weight,
                changed_weight=args.changed_weight,
            )
            loss = _masked_smooth_l1(
                pred_xy,
                batch["neighbor_future_xy"],
                batch["neighbor_mask"],
                neighbor_weights=agent_weights,
            )
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        metrics = _eval(
            model,
            val_loader,
            device=device,
            export_path=os.path.join(args.out_dir, f"val_predictions_epoch{epoch + 1:02d}.json"),
            affected_weight=args.affected_weight,
            changed_weight=args.changed_weight,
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
            max_neighbors=args.max_neighbors,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        torch.save(payload, os.path.join(args.out_dir, "last_joint_scene_model.pt"))
        if metrics["FDE"] < best_fde:
            best_fde = metrics["FDE"]
            torch.save(payload, best_ckpt)

        summary = {
            "samples_jsons": summary_samples,
            "train_jsonls": [os.path.abspath(path) for path in args.train_jsonls] if args.train_jsonls else [],
            "val_jsonls": [os.path.abspath(path) for path in args.val_jsonls] if args.val_jsonls else [],
            "out_dir": os.path.abspath(args.out_dir),
            "train_size": len(train_set),
            "val_size": len(val_set),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_neighbors": args.max_neighbors,
            "device": str(device),
            "affected_weight": args.affected_weight,
            "changed_weight": args.changed_weight,
            "best_ckpt": best_ckpt,
            "history": history,
        }
        with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        _plot_history(history, os.path.join(args.out_dir, "training_curves.png"))

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
