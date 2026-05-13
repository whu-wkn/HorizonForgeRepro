import argparse
import json
import math
from pathlib import Path


def _ade_fde(pred_xy: list[list[float]], gt_xy: list[list[float]]) -> tuple[float, float]:
    dists = [math.dist(pred, gt) for pred, gt in zip(pred_xy, gt_xy)]
    return float(sum(dists) / max(1, len(dists))), float(dists[-1])


def _mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def _reduce_pairs(pairs: list[tuple[float, float]]) -> dict[str, float]:
    return {
        "ADE": _mean([pair[0] for pair in pairs]),
        "FDE": _mean([pair[1] for pair in pairs]),
    }


def _mix_xy(pred_xy: list[list[float]], fallback_xy: list[list[float]], weight: float) -> list[list[float]]:
    weight = float(max(0.0, min(1.0, weight)))
    return [
        [
            weight * float(pred[0]) + (1.0 - weight) * float(fallback[0]),
            weight * float(pred[1]) + (1.0 - weight) * float(fallback[1]),
        ]
        for pred, fallback in zip(pred_xy, fallback_xy)
    ]


def _evaluate_threshold(
    joint_predictions: list[dict],
    selector_map: dict[tuple[str, str, str, str], float],
    threshold: float,
    mode: str = "hard",
    prob_power: float = 1.0,
) -> dict:
    buckets = {
        "all": {name: [] for name in ["pred", "cv", "learned", "oracle"]},
        "affected": {name: [] for name in ["pred", "cv", "learned", "oracle"]},
        "changed": {name: [] for name in ["pred", "cv", "learned", "oracle"]},
        "unchanged": {name: [] for name in ["pred", "cv", "learned", "oracle"]},
    }
    counts = {"all": 0, "affected": 0, "changed": 0, "unchanged": 0, "selected": 0, "missing_selector": 0}

    for row in joint_predictions:
        scenario_id = str(row["scene_id"])
        target_object_id = str(row["target_instance_id"])
        center_frame = int(row["center_frame"])
        prefix = f"{scenario_id}_{target_object_id}_{center_frame}_"
        intervention_name = str(row["sample_key"])[len(prefix) :]

        for neighbor_id, valid, affected, changed, pred_xy, gt_xy, cv_xy in zip(
            row["neighbor_ids"],
            row["neighbor_mask"],
            row["neighbor_affected_mask"],
            row["neighbor_changed_mask"],
            row["predicted_neighbor_future_xy"],
            row["gt_neighbor_future_xy"],
            row["cv_neighbor_future_xy"],
        ):
            if not valid:
                continue

            key = (scenario_id, target_object_id, intervention_name, str(neighbor_id))
            pred_prob = selector_map.get(key)
            if pred_prob is None:
                counts["missing_selector"] += 1
                use_pred = False
                learned_xy = cv_xy
            else:
                use_pred = bool(pred_prob >= float(threshold))
                if mode == "soft":
                    learned_xy = _mix_xy(pred_xy, cv_xy, float(pred_prob) ** float(prob_power))
                else:
                    learned_xy = pred_xy if use_pred else cv_xy
            oracle_xy = pred_xy if changed else cv_xy

            scores = {
                "pred": _ade_fde(pred_xy, gt_xy),
                "cv": _ade_fde(cv_xy, gt_xy),
                "learned": _ade_fde(learned_xy, gt_xy),
                "oracle": _ade_fde(oracle_xy, gt_xy),
            }

            counts["all"] += 1
            counts["selected"] += int(use_pred)
            for name, score in scores.items():
                buckets["all"][name].append(score)

            if affected:
                counts["affected"] += 1
                for name, score in scores.items():
                    buckets["affected"][name].append(score)
            if changed:
                counts["changed"] += 1
                for name, score in scores.items():
                    buckets["changed"][name].append(score)
            if not changed:
                counts["unchanged"] += 1
                for name, score in scores.items():
                    buckets["unchanged"][name].append(score)

    out = {
        "counts": counts,
        "threshold": float(threshold),
        "mode": str(mode),
        "prob_power": float(prob_power),
    }
    for subset_name, subset_scores in buckets.items():
        out[subset_name] = {}
        for mode_name, pairs in subset_scores.items():
            reduced = _reduce_pairs(pairs)
            out[subset_name][f"{mode_name}_ADE"] = reduced["ADE"]
            out[subset_name][f"{mode_name}_FDE"] = reduced["FDE"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate learned/oracle gating for CounterPhys val predictions.")
    parser.add_argument("--joint_val_json", required=True)
    parser.add_argument("--selector_val_json", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mode", choices=["hard", "soft"], default="hard")
    parser.add_argument("--prob_power", type=float, default=1.0)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--sweep_start", type=float, default=0.05)
    parser.add_argument("--sweep_stop", type=float, default=0.95)
    parser.add_argument("--sweep_step", type=float, default=0.05)
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()

    joint_obj = json.load(open(args.joint_val_json, "r", encoding="utf-8"))
    selector_obj = json.load(open(args.selector_val_json, "r", encoding="utf-8"))

    selector_map = {
        (
            str(row["scenario_id"]),
            str(row["target_object_id"]),
            str(row["intervention_name"]),
            str(row["candidate_object_id"]),
        ): float(row["pred_prob"])
        for row in selector_obj["predictions"]
    }

    if args.sweep:
        thresholds = []
        current = float(args.sweep_start)
        stop = float(args.sweep_stop)
        step = float(args.sweep_step)
        while current <= stop + 1e-8:
            thresholds.append(round(current, 6))
            current += step
        sweep_results = [
            _evaluate_threshold(
                joint_obj["predictions"],
                selector_map,
                threshold,
                mode=args.mode,
                prob_power=args.prob_power,
            )
            for threshold in thresholds
        ]
        out = {
            "sweep": sweep_results,
            "best_all_ADE": min(sweep_results, key=lambda item: item["all"]["learned_ADE"]),
            "best_all_FDE": min(sweep_results, key=lambda item: item["all"]["learned_FDE"]),
            "best_affected_FDE": min(sweep_results, key=lambda item: item["affected"]["learned_FDE"]),
        }
    else:
        out = _evaluate_threshold(
            joint_obj["predictions"],
            selector_map,
            float(args.threshold),
            mode=args.mode,
            prob_power=args.prob_power,
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
