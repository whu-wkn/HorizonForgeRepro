import argparse
import json
import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from horizonforge_repro.forecasting.counterphys_wayformer_official import (
    CounterPhysWayformerOfficialDataset,
    Wayformer,
    build_counterphys_wayformer_config,
)


def _move_input_dict(input_dict: dict, device: torch.device) -> dict:
    out = {}
    for k, v in input_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


@torch.no_grad()
def _eval(model: Wayformer, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    losses: List[float] = []
    minades: List[float] = []
    minfdes: List[float] = []
    for batch in loader:
        batch = {"batch_size": batch["batch_size"], "input_dict": _move_input_dict(batch["input_dict"], device)}
        output, loss = model(batch)
        losses.append(float(loss.detach().cpu()))

        gt = batch["input_dict"]["center_gt_trajs"]
        gt_mask = batch["input_dict"]["center_gt_trajs_mask"]
        pred = output["predicted_trajectory"][..., :2]
        ade = torch.norm(pred - gt[:, None, :, :2], dim=-1)
        valid = gt_mask[:, None, :].float()
        ade_modes = (ade * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
        fde_idx = batch["input_dict"]["center_gt_final_valid_idx"].long().view(-1, 1, 1).repeat(1, pred.shape[1], 1)
        fde = torch.gather(ade, -1, fde_idx).squeeze(-1)
        minades.extend(torch.min(ade_modes, dim=-1).values.detach().cpu().tolist())
        minfdes.extend(torch.min(fde, dim=-1).values.detach().cpu().tolist())

    return {
        "val_loss": float(np.mean(losses)) if losses else float("nan"),
        "minADE": float(np.mean(minades)) if minades else float("nan"),
        "minFDE": float(np.mean(minfdes)) if minfdes else float("nan"),
    }


def _plot_history(history: List[dict], out_path: str) -> None:
    if not history:
        return
    epochs = [row["epoch"] for row in history]
    train_loss = [row.get("train_loss", float("nan")) for row in history]
    val_loss = [row.get("val_loss", float("nan")) for row in history]
    minade = [row.get("minADE", float("nan")) for row in history]
    minfde = [row.get("minFDE", float("nan")) for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="train_loss")
    axes[0].plot(epochs, val_loss, marker="o", label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, minade, marker="o", label="minADE")
    axes[1].plot(epochs, minfde, marker="o", label="minFDE")
    axes[1].set_title("Forecast Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train official UniTraj Wayformer on CounterPhys interaction samples.")
    parser.add_argument("--samples_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--max_agents", type=int, default=16)
    parser.add_argument("--map_points", type=int, default=20)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_ckpt", default="")
    parser.add_argument("--resume_summary", default="")
    parser.add_argument("--save_every_epoch", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train_set = CounterPhysWayformerOfficialDataset(
        samples_json=args.samples_json,
        split="train",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_agents=args.max_agents,
        map_points=args.map_points,
        max_samples=args.max_train_samples,
    )
    val_set = CounterPhysWayformerOfficialDataset(
        samples_json=args.samples_json,
        split="val",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_agents=args.max_agents,
        map_points=args.map_points,
        max_samples=args.max_val_samples,
    )
    assert len(train_set) > 0, "empty train set"
    first = train_set[0]
    config = build_counterphys_wayformer_config(
        past_len=first["obj_trajs"].shape[1],
        future_len=first["center_gt_trajs"].shape[0],
        max_num_agents=args.max_agents,
        max_num_roads=first["map_polylines"].shape[0],
        max_points_per_lane=first["map_polylines"].shape[1],
    )
    config["learning_rate"] = args.lr
    config["train_batch_size"] = args.batch_size
    config["eval_batch_size"] = max(args.batch_size, 128)
    config["max_epochs"] = args.epochs

    device = torch.device(args.device)
    model = Wayformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_set.collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=max(args.batch_size, 128),
        shuffle=False,
        collate_fn=val_set.collate_fn,
    )

    best_fde = float("inf")
    history = []
    best_ckpt = os.path.join(args.out_dir, "best_wayformer_official.pt")
    if args.resume_summary:
        with open(args.resume_summary, "r", encoding="utf-8") as f:
            prev_summary = json.load(f)
        history = list(prev_summary.get("history", []))
        if history:
            best_fde = min(float(row.get("minFDE", float("inf"))) for row in history)
    if args.resume_ckpt:
        ckpt = torch.load(args.resume_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "config" in ckpt:
            config.update(ckpt["config"])
    start_epoch = len(history)

    for epoch in range(start_epoch, start_epoch + args.epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = {"batch_size": batch["batch_size"], "input_dict": _move_input_dict(batch["input_dict"], device)}
            optimizer.zero_grad(set_to_none=True)
            _output, loss = model(batch)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        metrics = _eval(model, val_loader, device)
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if metrics["minFDE"] < best_fde:
            best_fde = metrics["minFDE"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": config,
                    "metrics": row,
                    "history": history,
                    "epoch": epoch + 1,
                },
                best_ckpt,
            )

        torch.save(
            {
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": config,
                "metrics": row,
                "history": history,
                "epoch": epoch + 1,
            },
            os.path.join(args.out_dir, "last_wayformer_official.pt"),
        )
        if args.save_every_epoch:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": config,
                    "metrics": row,
                    "history": history,
                    "epoch": epoch + 1,
                },
                os.path.join(args.out_dir, f"epoch_{epoch + 1:03d}.pt"),
            )

        summary = {
            "samples_json": os.path.abspath(args.samples_json),
            "out_dir": os.path.abspath(args.out_dir),
            "train_size": len(train_set),
            "val_size": len(val_set),
            "epochs": start_epoch + args.epochs,
            "batch_size": args.batch_size,
            "device": str(device),
            "best_ckpt": best_ckpt,
            "history": history,
        }
        with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        _plot_history(history, os.path.join(args.out_dir, "training_curves.png"))

    summary = {
        "samples_json": os.path.abspath(args.samples_json),
        "out_dir": os.path.abspath(args.out_dir),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "epochs": start_epoch + args.epochs,
        "batch_size": args.batch_size,
        "device": str(device),
        "best_ckpt": best_ckpt,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _plot_history(history, os.path.join(args.out_dir, "training_curves.png"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
