import argparse
import json

from horizonforge_repro.forecasting.counterphys_intervention_dataset import (
    export_counterphys_intervention_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export sparse-intervention counterfactual response annotations from TrafficBots WOMD h5."
    )
    parser.add_argument("--h5_path", required=True)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--split_name", default="")
    parser.add_argument("--current_step", type=int, default=10)
    parser.add_argument("--history_steps", type=int, default=11)
    parser.add_argument("--future_steps", type=int, default=30)
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--targets_mode", choices=["predict_only", "all_vehicles"], default="predict_only")
    parser.add_argument("--max_candidate_agents", type=int, default=16)
    parser.add_argument("--neighborhood_radius_m", type=float, default=45.0)
    parser.add_argument("--risk_distance_m", type=float, default=10.0)
    parser.add_argument("--clearance_drop_threshold_m", type=float, default=2.0)
    parser.add_argument("--same_time_drop_threshold_m", type=float, default=2.0)
    parser.add_argument("--ttc_margin_s", type=float, default=0.5)
    parser.add_argument("--affected_score_threshold", type=float, default=1.5)
    parser.add_argument("--num_sparse_anchors", type=int, default=4)
    args = parser.parse_args()

    summary = export_counterphys_intervention_dataset(
        h5_path=args.h5_path,
        out_jsonl=args.out_jsonl,
        split_name=args.split_name,
        current_step=args.current_step,
        history_steps=args.history_steps,
        future_steps=args.future_steps,
        max_episodes=args.max_episodes,
        targets_mode=args.targets_mode,
        max_candidate_agents=args.max_candidate_agents,
        neighborhood_radius_m=args.neighborhood_radius_m,
        risk_distance_m=args.risk_distance_m,
        clearance_drop_threshold_m=args.clearance_drop_threshold_m,
        same_time_drop_threshold_m=args.same_time_drop_threshold_m,
        ttc_margin_s=args.ttc_margin_s,
        affected_score_threshold=args.affected_score_threshold,
        num_sparse_anchors=args.num_sparse_anchors,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
