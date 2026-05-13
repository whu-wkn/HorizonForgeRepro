import argparse
import json
import random
from pathlib import Path


def _group_key(record: dict) -> tuple[str, int, int]:
    return (
        str(record.get("scenario_id", "")),
        int(record.get("target", {}).get("object_id", -1)),
        int(record.get("current_step", -1)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Split CounterPhys intervention JSONL by grouped event key.")
    parser.add_argument("--in_jsonl", required=True)
    parser.add_argument("--train_out", required=True)
    parser.add_argument("--val_out", required=True)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_path = Path(args.in_jsonl)
    train_out = Path(args.train_out)
    val_out = Path(args.val_out)
    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in in_path.open("r", encoding="utf-8") if line.strip()]
    unique_keys = []
    seen = set()
    for row in rows:
        key = _group_key(row)
        if key not in seen:
            seen.add(key)
            unique_keys.append(key)

    rng = random.Random(args.seed)
    rng.shuffle(unique_keys)
    val_count = max(1, int(round(len(unique_keys) * float(args.val_ratio))))
    val_keys = set(unique_keys[:val_count])

    train_rows = []
    val_rows = []
    for row in rows:
        if _group_key(row) in val_keys:
            val_rows.append(row)
        else:
            train_rows.append(row)

    with train_out.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with val_out.open("w", encoding="utf-8") as f:
        for row in val_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "in_jsonl": str(in_path.resolve()),
        "train_out": str(train_out.resolve()),
        "val_out": str(val_out.resolve()),
        "num_records": len(rows),
        "num_groups": len(unique_keys),
        "train_records": len(train_rows),
        "val_records": len(val_rows),
        "train_groups": len(unique_keys) - val_count,
        "val_groups": val_count,
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
