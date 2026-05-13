import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
UNITRAJ_ROOT = ROOT / "third_party" / "UniTraj"
if str(UNITRAJ_ROOT) not in sys.path:
    sys.path.insert(0, str(UNITRAJ_ROOT))

from unitraj.models.autobot.autobot import AutoBotEgo  # noqa: E402

from horizonforge_repro.forecasting.counterphys_autobot import (  # noqa: E402
    CounterPhysAutoBotDataset,
    default_autobot_config,
)


def _move_batch(batch: dict, device: torch.device) -> dict:
    moved = {"batch_size": batch["batch_size"], "batch_sample_count": batch["batch_sample_count"], "input_dict": {}}
    for key, value in batch["input_dict"].items():
        if isinstance(value, torch.Tensor):
            moved["input_dict"][key] = value.to(device)
        else:
            moved["input_dict"][key] = value
    return moved


@torch.no_grad()
def _run_eval(model: AutoBotEgo, loader: DataLoader, device: torch.device, export_path: str = "") -> dict:
    model.eval()
    losses: List[float] = []
    minade_list: List[float] = []
    minfde_list: List[float] = []
    exports: List[dict] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        prediction, loss = model.forward(batch)
        losses.append(float(loss.detach().cpu()))

        gt = batch["input_dict"]["center_gt_trajs"][..., :2]
        gt_mask = batch["input_dict"]["center_gt_trajs_mask"].bool()
        pred = prediction["predicted_trajectory"][..., :2]
        diff = torch.norm(pred - gt.unsqueeze(1), dim=-1)
        ade = (diff * gt_mask.unsqueeze(1)).sum(dim=-1) / gt_mask.unsqueeze(1).sum(dim=-1).clamp(min=1)
        minade = ade.min(dim=1).values
        final_idx = batch["input_dict"]["center_gt_final_valid_idx"].long().view(-1, 1, 1).repeat(1, pred.shape[1], 1)
        fde = torch.gather(diff, -1, final_idx).squeeze(-1)
        minfde = fde.min(dim=1).values
        minade_list.extend(minade.detach().cpu().tolist())
        minfde_list.extend(minfde.detach().cpu().tolist())

        probs = prediction["predicted_probability"].detach().cpu().numpy()
        pred_np = prediction["predicted_trajectory"][..., :2].detach().cpu().numpy()
        for i in range(batch["batch_size"]):
            exports.append(
                {
                    "scenario_id": batch["input_dict"]["scenario_id"][i],
                    "center_objects_id": batch["input_dict"]["center_objects_id"][i],
                    "meta_center_frame": int(batch["input_dict"]["meta_center_frame"][i].cpu().item()),
                    "neighbor_ids": list(batch["input_dict"]["meta_neighbor_ids"][i]),
                    "predicted_probability": probs[i].tolist(),
                    "predicted_trajectory_xy": pred_np[i].tolist(),
                    "gt_trajectory_xy": gt[i].detach().cpu().numpy().tolist(),
                }
            )

    metrics = {
        "val_loss": float(np.mean(losses)) if losses else math.nan,
        "minADE": float(np.mean(minade_list)) if minade_list else math.nan,
        "minFDE": float(np.mean(minfde_list)) if minfde_list else math.nan,
        "num_eval_samples": len(exports),
    }
    if export_path:
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "predictions": exports}, f, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CounterPhys learned predictor with UniTraj AutoBot backbone.")
    parser.add_argument("--samples_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=7.5e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    train_set = CounterPhysAutoBotDataset(
        samples_json=args.samples_json,
        split="train",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_samples=args.max_train_samples,
    )
    val_set = CounterPhysAutoBotDataset(
        samples_json=args.samples_json,
        split="val",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_samples=args.max_val_samples,
    )
    assert len(train_set) > 0, "empty train set"
    sample0 = train_set[0]
    cfg = default_autobot_config(
        past_len=sample0["obj_trajs"].shape[1],
        future_len=sample0["center_gt_trajs"].shape[0],
    )
    cfg["learning_rate"] = args.lr
    cfg["max_epochs"] = args.epochs

    device = torch.device(args.device)
    model = AutoBotEgo(config=cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-4)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=train_set.collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=val_set.collate_fn,
    )

    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_ckpt = os.path.join(args.out_dir, "best_autobot.pt")

    for epoch in range(args.epochs):
        model.train()
        train_losses: List[float] = []
        for batch in train_loader:
            batch = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            prediction, loss = model.forward(batch)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        metrics = _run_eval(
            model,
            val_loader,
            device=device,
            export_path=os.path.join(args.out_dir, f"val_predictions_epoch{epoch+1:02d}.json"),
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if metrics["val_loss"] < best_val:
            best_val = metrics["val_loss"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch + 1,
                    "metrics": row,
                },
                best_ckpt,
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
    import math

    main()
