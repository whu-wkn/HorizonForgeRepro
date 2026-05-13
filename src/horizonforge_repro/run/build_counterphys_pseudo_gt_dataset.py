import argparse
import json

from horizonforge_repro.forecasting.counterphys_pseudo_gt import build_pseudo_gt_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a no-manual-annotation pseudo-GT dataset for sparse-intervention CounterPhys records."
    )
    parser.add_argument("--in_jsonl", required=True)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--risk_distance_m", type=float, default=10.0)
    parser.add_argument("--collision_distance_m", type=float, default=3.0)
    parser.add_argument("--max_clearance_drop_m", type=float, default=0.5)
    parser.add_argument("--unaffected_shift_tolerance_m", type=float, default=0.75)
    parser.add_argument("--max_brake_frames", type=int, default=10)
    parser.add_argument("--max_stop_margin_frames", type=int, default=5)
    parser.add_argument("--max_hold_frames", type=int, default=4)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--rollout_bank_jsonl", default="")
    parser.add_argument("--strict_unaffected_keep", action="store_true")
    args = parser.parse_args()

    summary = build_pseudo_gt_dataset(
        in_jsonl=args.in_jsonl,
        out_jsonl=args.out_jsonl,
        risk_distance_m=args.risk_distance_m,
        collision_distance_m=args.collision_distance_m,
        max_clearance_drop_m=args.max_clearance_drop_m,
        unaffected_shift_tolerance_m=args.unaffected_shift_tolerance_m,
        max_brake_frames=args.max_brake_frames,
        max_stop_margin_frames=args.max_stop_margin_frames,
        max_hold_frames=args.max_hold_frames,
        max_records=args.max_records,
        rollout_bank_jsonl=args.rollout_bank_jsonl,
        strict_unaffected_keep=args.strict_unaffected_keep,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
