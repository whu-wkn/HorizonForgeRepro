import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multiple CounterPhys sample JSON files.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input sample JSON paths.")
    parser.add_argument("--out_json", required=True, help="Merged output JSON path.")
    args = parser.parse_args()

    merged = []
    scene_counts = {}
    for path_str in args.inputs:
        path = Path(path_str)
        raw = json.loads(path.read_text())
        samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
        merged.extend(samples)
        for sample in samples:
            scene_id = str(sample.get("scene_id", "unknown"))
            scene_counts[scene_id] = scene_counts.get(scene_id, 0) + 1

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"samples": merged}, indent=2))

    summary = {
        "out_json": str(out_path.resolve()),
        "num_inputs": len(args.inputs),
        "num_samples": len(merged),
        "scene_counts": scene_counts,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
