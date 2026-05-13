import argparse
import json
import math
import os
from typing import Dict, List

import numpy as np
import torch

from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    summarize_forecast_interactions,
)
from horizonforge_repro.forecasting.counterphys_response import ResponseMLP, _compute_cv_rollout


def _yaw_deg_to_rot(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _world_to_local(points_world: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    return (points_world - ref_translation[None, :]) @ rot


def _local_to_world(points_local: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    return points_local @ rot.T + ref_translation[None, :]


def _compute_heading(positions_xyz: np.ndarray, fallback_yaw_deg: float) -> np.ndarray:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float64)
    yaw_deg = np.full((positions_xyz.shape[0],), float(fallback_yaw_deg), dtype=np.float64)
    if positions_xyz.shape[0] < 2:
        return yaw_deg
    diffs = np.zeros((positions_xyz.shape[0], 2), dtype=np.float64)
    diffs[0] = positions_xyz[1, :2] - positions_xyz[0, :2]
    diffs[1:] = positions_xyz[1:, :2] - positions_xyz[:-1, :2]
    for i in range(positions_xyz.shape[0]):
        dx, dy = diffs[i]
        if abs(dx) + abs(dy) > 1e-6:
            yaw_deg[i] = math.degrees(math.atan2(dy, dx))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply learned target-conditioned response predictor to CounterPhys forecast.json.")
    parser.add_argument("--forecast_json", required=True)
    parser.add_argument("--response_ckpt", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--safe_distance_m", type=float, default=4.5)
    args = parser.parse_args()

    forecast = json.load(open(args.forecast_json, "r", encoding="utf-8"))
    ckpt = torch.load(args.response_ckpt, map_location="cpu")
    history_frames = int(ckpt["history_frames"])
    future_frames = int(ckpt["future_frames"])
    model = ResponseMLP(history_frames=history_frames, future_frames=future_frames)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(torch.device(args.device))

    target_world = np.asarray(forecast["target_agent"]["world_positions_xyz"], dtype=np.float64)
    target_yaw = np.asarray(forecast["target_agent"]["yaw_deg"], dtype=np.float64)
    total_frames = target_world.shape[0]
    interaction_risk_distance_m = max(float(args.safe_distance_m) * 2.0, 6.0)
    ref_translation = target_world[0].copy()
    ref_yaw_deg = float(target_yaw[0])
    target_local = _world_to_local(target_world, ref_translation, ref_yaw_deg)
    rollout_frames = min(future_frames, total_frames)
    target_future_local = target_local[:rollout_frames, :2].astype(np.float32)

    updated_neighbors = []
    for neighbor in forecast.get("neighbors", []):
        original_world = np.asarray(neighbor["original_positions_xyz"], dtype=np.float64)
        if original_world.shape[0] < history_frames:
            updated_neighbors.append(neighbor)
            continue
        neighbor_hist_world = original_world[:history_frames]
        neighbor_hist_local = _world_to_local(neighbor_hist_world, ref_translation, ref_yaw_deg)[:, :2].astype(np.float32)
        cv_future_local = _compute_cv_rollout(neighbor_hist_local, future_len=rollout_frames)

        with torch.no_grad():
            pred_local = model(
                torch.from_numpy(neighbor_hist_local[None]).to(args.device),
                torch.from_numpy(target_future_local[None]).to(args.device),
                torch.from_numpy(cv_future_local[None]).to(args.device),
            )[0].detach().cpu().numpy()

        pred_world_xy = _local_to_world(
            np.concatenate([pred_local, np.zeros((pred_local.shape[0], 1), dtype=np.float32)], axis=1),
            ref_translation,
            ref_yaw_deg,
        )
        pred_world_xyz = pred_world_xy.astype(np.float64)
        if original_world.shape[1] >= 3:
            pred_world_xyz[:, 2] = original_world[min(history_frames - 1, original_world.shape[0] - 1), 2]

        if total_frames > rollout_frames:
            if "predicted_positions_xyz" in neighbor and len(neighbor["predicted_positions_xyz"]) >= total_frames:
                tail = np.asarray(neighbor["predicted_positions_xyz"], dtype=np.float64)[rollout_frames:total_frames]
            else:
                tail = np.repeat(pred_world_xyz[-1:, :], total_frames - rollout_frames, axis=0)
            pred_world_xyz = np.concatenate([pred_world_xyz, tail], axis=0)

        pred_yaw_deg = _compute_heading(
            pred_world_xyz,
            fallback_yaw_deg=float(neighbor.get("predicted_yaw_deg", [0.0])[0] if neighbor.get("predicted_yaw_deg") else 0.0),
        )
        learned_min_dist = float(
            np.linalg.norm(pred_world_xyz[:rollout_frames, :2] - target_world[:rollout_frames, :2], axis=1).min()
        )
        final_world_xyz = pred_world_xyz
        final_yaw_deg = pred_yaw_deg
        final_min_dist = learned_min_dist
        final_mode = "learned_response_mlp"

        fallback_positions = neighbor.get("predicted_positions_xyz")
        if fallback_positions:
            fallback_world_xyz = np.asarray(fallback_positions, dtype=np.float64)
            fallback_min_dist = float(
                np.linalg.norm(
                    fallback_world_xyz[:rollout_frames, :2] - target_world[:rollout_frames, :2],
                    axis=1,
                ).min()
            )
            if learned_min_dist < args.safe_distance_m and fallback_min_dist > learned_min_dist:
                final_world_xyz = fallback_world_xyz
                if neighbor.get("predicted_yaw_deg"):
                    final_yaw_deg = np.asarray(neighbor["predicted_yaw_deg"], dtype=np.float64)
                else:
                    final_yaw_deg = _compute_heading(
                        final_world_xyz,
                        fallback_yaw_deg=float(
                            neighbor.get("predicted_yaw_deg", [0.0])[0]
                            if neighbor.get("predicted_yaw_deg")
                            else 0.0
                        ),
                    )
                final_min_dist = fallback_min_dist
                final_mode = f"fallback_{neighbor.get('response_mode', 'rule')}"

        updated = dict(neighbor)
        updated["predicted_positions_xyz"] = final_world_xyz.tolist()
        updated["predicted_yaw_deg"] = final_yaw_deg.tolist()
        updated["min_distance_m"] = final_min_dist
        updated["response_mode"] = final_mode
        updated_neighbors.append(
            annotate_neighbor_interaction(
                updated,
                target_xyz=target_world,
                risk_distance_m=interaction_risk_distance_m,
                collision_distance_m=float(args.safe_distance_m),
            )
        )

    forecast["neighbors"] = updated_neighbors
    forecast["interaction_summary"] = summarize_forecast_interactions(
        forecast,
        risk_distance_m=interaction_risk_distance_m,
        collision_distance_m=float(args.safe_distance_m),
    )
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(forecast, f, indent=2)
    print(args.out_json)


if __name__ == "__main__":
    main()
