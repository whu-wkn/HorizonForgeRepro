import argparse
import json

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CounterPhys training curves from train_summary.json.")
    parser.add_argument("--summary_json", required=True)
    parser.add_argument("--out_png", required=True)
    args = parser.parse_args()

    with open(args.summary_json, "r", encoding="utf-8") as f:
        summary = json.load(f)
    history = summary.get("history", [])
    if not history:
        raise ValueError("summary has empty history")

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
    fig.savefig(args.out_png, dpi=160)
    plt.close(fig)
    print(args.out_png)


if __name__ == "__main__":
    main()

