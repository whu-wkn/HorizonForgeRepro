import argparse
import json
import os
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from horizonforge_repro.forecasting.counterphys_wayformer_response import (
    CounterPhysWayformerResponse,
    CounterPhysWayformerResponseDataset,
    compute_response_metrics,
    export_prediction_preview,
)


def _move(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


@torch.no_grad()
def _eval(
    model: CounterPhysWayformerResponse,
    loader: DataLoader,
    device: torch.device,
    export_predictions_path: str = "",
    preview_path: str = "",
) -> dict:
    model.eval()
    losses: List[float] = []
    exports: List[dict] = []
    all_pred = []
    all_gt = []
    preview_saved = False
    for batch in loader:
        batch = _move(batch, device)
        pred = model(
            target_future_feats=batch["target_future_feats"],
            neighbor_history_feats=batch["neighbor_history_feats"],
            context_history_feats=batch["context_history_feats"],
            context_history_pad_mask=batch["context_history_pad_mask"],
            cv_future_xy=batch["cv_future_xy"],
        )
        loss = F.smooth_l1_loss(pred, batch["neighbor_future_xy"])
        losses.append(float(loss.detach().cpu()))
        all_pred.append(pred.detach().cpu())
        all_gt.append(batch["neighbor_future_xy"].detach().cpu())
        if preview_path and not preview_saved:
            export_prediction_preview(batch, pred, preview_path)
            preview_saved = True
        for i in range(pred.shape[0]):
            exports.append(
                {
                    "scenario_id": batch["scenario_id"][i],
                    "scene_id": batch["scene_id"][i],
                    "target_instance_id": batch["target_instance_id"][i],
                    "neighbor_instance_id": batch["neighbor_instance_id"][i],
                    "context_neighbor_ids": batch["context_neighbor_ids"][i],
                    "predicted_neighbor_future_xy": pred[i].detach().cpu().numpy().tolist(),
                    "gt_neighbor_future_xy": batch["neighbor_future_xy"][i].detach().cpu().numpy().tolist(),
                }
            )
    pred_cat = torch.cat(all_pred, dim=0)
    gt_cat = torch.cat(all_gt, dim=0)
    metrics = {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        **compute_response_metrics(pred_cat, gt_cat),
    }
    if export_predictions_path:
        with open(export_predictions_path, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "predictions": exports}, f, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Wayformer-style target-conditioned response predictor for CounterPhys.")
    parser.add_argument("--samples_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_context_neighbors", type=int, default=6)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_latents", type=int, default=32)
    parser.add_argument("--num_encoder_blocks", type=int, default=3)
    parser.add_argument("--num_decoder_layers", type=int, default=3)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train_set = CounterPhysWayformerResponseDataset(
        samples_json=args.samples_json,
        split="train",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_context_neighbors=args.max_context_neighbors,
        max_samples=args.max_train_samples,
    )
    val_set = CounterPhysWayformerResponseDataset(
        samples_json=args.samples_json,
        split="val",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_context_neighbors=args.max_context_neighbors,
        max_samples=args.max_val_samples,
    )
    assert len(train_set) > 0
    first = train_set[0]
    device = torch.device(args.device)

    model = CounterPhysWayformerResponse(
        history_frames=first["neighbor_history_feats"].shape[0],
        future_frames=first["neighbor_future_xy"].shape[0],
        hidden_dim=args.hidden_dim,
        max_context_neighbors=args.max_context_neighbors,
        num_latents=args.num_latents,
        num_encoder_blocks=args.num_encoder_blocks,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=train_set.collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=val_set.collate_fn)

    best_fde = float("inf")
    best_ckpt = os.path.join(args.out_dir, "best_wayformer_response.pt")
    history = []

    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(
                target_future_feats=batch["target_future_feats"],
                neighbor_history_feats=batch["neighbor_history_feats"],
                context_history_feats=batch["context_history_feats"],
                context_history_pad_mask=batch["context_history_pad_mask"],
                cv_future_xy=batch["cv_future_xy"],
            )
            loss = F.smooth_l1_loss(pred, batch["neighbor_future_xy"])
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        metrics = _eval(
            model,
            val_loader,
            device=device,
            export_predictions_path=os.path.join(args.out_dir, f"val_predictions_epoch{epoch+1:02d}.json"),
            preview_path=os.path.join(args.out_dir, "prediction_preview_best.png"),
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if metrics["FDE"] < best_fde:
            best_fde = metrics["FDE"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "history_frames": first["neighbor_history_feats"].shape[0],
                    "future_frames": first["neighbor_future_xy"].shape[0],
                    "hidden_dim": args.hidden_dim,
                    "max_context_neighbors": args.max_context_neighbors,
                    "num_latents": args.num_latents,
                    "num_encoder_blocks": args.num_encoder_blocks,
                    "num_decoder_layers": args.num_decoder_layers,
                    "num_heads": args.num_heads,
                    "dropout": args.dropout,
                    "metrics": row,
                },
                best_ckpt,
            )
            _eval(
                model,
                val_loader,
                device=device,
                export_predictions_path=os.path.join(args.out_dir, "val_predictions_best.json"),
                preview_path=os.path.join(args.out_dir, "prediction_preview_best.png"),
            )

    summary = {
        "samples_json": os.path.abspath(args.samples_json),
        "out_dir": os.path.abspath(args.out_dir),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "best_ckpt": best_ckpt,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
