import argparse
import json
import os

import numpy as np
import torch

from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    summarize_forecast_interactions,
)
from horizonforge_repro.forecasting.counterphys_joint_rollout_model import (
    CounterPhysJointRolloutModel,
    apply_rollout_predictions_to_forecast,
)
from horizonforge_repro.forecasting.counterphys_joint_scene_model import (
    compute_xy_features,
    world_to_local,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply stronger scene-level autoregressive joint rollout model to CounterPhys forecast."
    )
    parser.add_argument("--forecast_json", required=True)
    parser.add_argument("--response_ckpt", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--safe_distance_m", type=float, default=4.5)
    args = parser.parse_args()

    with open(args.forecast_json, "r", encoding="utf-8") as f:
        forecast = json.load(f)
    ckpt = torch.load(args.response_ckpt, map_location="cpu")
    model = CounterPhysJointRolloutModel(
        history_frames=int(ckpt["history_frames"]),
        future_frames=int(ckpt["future_frames"]),
        feature_dim=int(ckpt.get("feature_dim", 6)),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_heads=int(ckpt.get("num_heads", 8)),
        num_layers=int(ckpt.get("num_layers", 4)),
        dropout=float(ckpt.get("dropout", 0.1)),
        residual_scale=float(ckpt.get("residual_scale", 0.75)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(torch.device(args.device))

    history_frames = int(ckpt["history_frames"])
    future_frames = int(ckpt["future_frames"])
    max_neighbors = int(ckpt.get("max_neighbors", 8))

    target_world = np.asarray(
        forecast["target_agent"]["world_positions_xyz"], dtype=np.float32
    )
    target_yaw_world = np.asarray(forecast["target_agent"]["yaw_deg"], dtype=np.float32)
    full_len = target_world.shape[0]
    rollout_frames = min(future_frames, full_len)
    ref_translation = target_world[0].copy()
    ref_yaw_deg = float(target_yaw_world[0])
    target_local_xyz = world_to_local(
        target_world[:rollout_frames], ref_translation, ref_yaw_deg
    )
    target_future_xy = np.zeros((future_frames, 2), dtype=np.float32)
    target_future_xy[:rollout_frames] = target_local_xyz[:, :2]
    if rollout_frames < future_frames:
        target_future_xy[rollout_frames:] = target_future_xy[rollout_frames - 1]
    target_future_yaw = np.zeros((future_frames,), dtype=np.float32)
    target_future_yaw[:rollout_frames] = (
        target_yaw_world[:rollout_frames] - ref_yaw_deg
    )
    if rollout_frames < future_frames:
        target_future_yaw[rollout_frames:] = target_future_yaw[rollout_frames - 1]
    target_future_feats = compute_xy_features(target_future_xy, target_future_yaw)

    scored = []
    for original_idx, neighbor in enumerate(forecast.get("neighbors", [])):
        hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
        hist_yaw = np.asarray(neighbor.get("history_yaw_deg", []), dtype=np.float32)
        if hist_world.shape[0] < history_frames or hist_yaw.shape[0] < history_frames:
            continue
        hist_world = hist_world[-history_frames:]
        hist_yaw = hist_yaw[-history_frames:]
        hist_local_xyz = world_to_local(hist_world, ref_translation, ref_yaw_deg)
        dist = float(np.linalg.norm(hist_local_xyz[-1, :2]))
        scored.append(
            {
                "dist": dist,
                "original_idx": original_idx,
                "neighbor": neighbor,
                "hist_world": hist_world,
                "hist_yaw": hist_yaw,
                "hist_local_xyz": hist_local_xyz,
            }
        )
    scored.sort(key=lambda row: row["dist"])
    scored = scored[:max_neighbors]

    neighbor_history_feats = np.zeros(
        (1, max_neighbors, history_frames, 6), dtype=np.float32
    )
    neighbor_mask = np.zeros((1, max_neighbors), dtype=bool)
    slot_to_meta = {}
    for slot, row in enumerate(scored):
        hist_local_xy = row["hist_local_xyz"][:, :2]
        hist_yaw_local = row["hist_yaw"] - ref_yaw_deg
        neighbor_history_feats[0, slot] = compute_xy_features(
            hist_local_xy, hist_yaw_local
        )
        neighbor_mask[0, slot] = True
        slot_to_meta[slot] = row

    with torch.no_grad():
        pred_xy = model(
            target_future_feats=torch.from_numpy(target_future_feats[None]).to(args.device),
            target_future_xy=torch.from_numpy(target_future_xy[None]).to(args.device),
            neighbor_history_feats=torch.from_numpy(neighbor_history_feats).to(args.device),
            neighbor_mask=torch.from_numpy(neighbor_mask).to(args.device),
        )[0].detach().cpu().numpy()

    updated_neighbors = apply_rollout_predictions_to_forecast(
        forecast=forecast,
        pred_local_xy=pred_xy,
        slot_to_meta=slot_to_meta,
        ref_translation=ref_translation,
        ref_yaw_deg=ref_yaw_deg,
        full_len=full_len,
        future_frames=future_frames,
    )

    interaction_risk_distance_m = max(float(args.safe_distance_m) * 2.0, 6.0)
    forecast["neighbors"] = [
        annotate_neighbor_interaction(
            neighbor,
            target_xyz=target_world,
            risk_distance_m=interaction_risk_distance_m,
            collision_distance_m=float(args.safe_distance_m),
        )
        for neighbor in updated_neighbors
    ]
    forecast["interaction_summary"] = summarize_forecast_interactions(
        forecast,
        risk_distance_m=interaction_risk_distance_m,
        collision_distance_m=float(args.safe_distance_m),
    )
    forecast["joint_rollout_model_meta"] = {
        "response_ckpt": os.path.abspath(args.response_ckpt),
        "history_frames": history_frames,
        "future_frames": future_frames,
        "predicted_neighbor_count": int(len(slot_to_meta)),
        "max_neighbors": max_neighbors,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(forecast, f, indent=2)
    print(args.out_json)


if __name__ == "__main__":
    main()
