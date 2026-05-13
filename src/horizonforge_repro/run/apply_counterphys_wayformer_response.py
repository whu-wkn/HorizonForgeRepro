import argparse
import json
import math
import os

import numpy as np
import torch

from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    summarize_forecast_interactions,
)
from horizonforge_repro.forecasting.counterphys_wayformer_response import (
    CounterPhysWayformerResponse,
    _compute_cv_rollout,
    _compute_heading_deg_from_positions,
    _compute_seq_features,
    _world_to_local,
)


def _local_to_world(points_local: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(ref_yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return points_local @ rot.T + ref_translation[None, :]


def _build_context_tensors(
    forecast: dict,
    current_neighbor_id: str,
    history_frames: int,
    max_context_neighbors: int,
    ref_translation: np.ndarray,
    ref_yaw_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    context_feats = np.zeros((max_context_neighbors, history_frames, 9), dtype=np.float32)
    context_pad = np.ones((max_context_neighbors, history_frames), dtype=bool)

    responder_last = None
    for neighbor in forecast["neighbors"]:
        if str(neighbor["instance_id"]) == str(current_neighbor_id):
            hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
            if hist_world.shape[0] >= 1:
                responder_last = hist_world[-1, :2]
            break
    scored = []
    for neighbor in forecast["neighbors"]:
        if str(neighbor["instance_id"]) == str(current_neighbor_id):
            continue
        hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
        if hist_world.shape[0] < history_frames:
            continue
        score = 0.0
        if responder_last is not None:
            score = float(np.linalg.norm(hist_world[-1, :2] - responder_last))
        scored.append((score, neighbor))
    scored.sort(key=lambda x: x[0])

    for slot, (_, neighbor) in enumerate(scored[:max_context_neighbors]):
        hist_world = np.asarray(neighbor["history_positions_xyz"], dtype=np.float32)[:history_frames]
        hist_yaw = np.asarray(neighbor.get("history_yaw_deg", []), dtype=np.float32)[:history_frames]
        hist_local = _world_to_local(hist_world, ref_translation, ref_yaw_deg)
        feats = _compute_seq_features(
            hist_local,
            hist_yaw - ref_yaw_deg,
            box_size_xyz=np.zeros((history_frames, 3), dtype=np.float32),
        )
        context_feats[slot] = feats
        context_pad[slot] = False
    return context_feats, context_pad


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Wayformer-style target-conditioned response predictor to CounterPhys forecast.")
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
    model = CounterPhysWayformerResponse(
        history_frames=history_frames,
        future_frames=future_frames,
        hidden_dim=int(ckpt["hidden_dim"]),
        max_context_neighbors=int(ckpt["max_context_neighbors"]),
        num_latents=int(ckpt["num_latents"]),
        num_encoder_blocks=int(ckpt["num_encoder_blocks"]),
        num_decoder_layers=int(ckpt["num_decoder_layers"]),
        num_heads=int(ckpt["num_heads"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(torch.device(args.device))

    target_world = np.asarray(forecast["target_agent"]["world_positions_xyz"], dtype=np.float32)
    target_yaw_deg = np.asarray(forecast["target_agent"]["yaw_deg"], dtype=np.float32)
    rollout_frames = min(future_frames, target_world.shape[0])
    interaction_risk_distance_m = max(float(args.safe_distance_m) * 2.0, 6.0)
    ref_translation = target_world[0].copy()
    ref_yaw_deg = float(target_yaw_deg[0])

    target_local = _world_to_local(target_world[:rollout_frames], ref_translation, ref_yaw_deg)
    target_future_feats = _compute_seq_features(
        target_local,
        target_yaw_deg[:rollout_frames] - ref_yaw_deg,
        box_size_xyz=np.zeros((rollout_frames, 3), dtype=np.float32),
    )

    updated_neighbors = []
    for neighbor in forecast.get("neighbors", []):
        hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
        hist_yaw = np.asarray(neighbor.get("history_yaw_deg", []), dtype=np.float32)
        if hist_world.shape[0] < history_frames:
            updated_neighbors.append(neighbor)
            continue

        hist_world = hist_world[-history_frames:]
        hist_yaw = hist_yaw[-history_frames:]
        hist_local = _world_to_local(hist_world, ref_translation, ref_yaw_deg)
        neighbor_history_feats = _compute_seq_features(
            hist_local,
            hist_yaw - ref_yaw_deg,
            box_size_xyz=np.zeros((history_frames, 3), dtype=np.float32),
        )
        cv_future_xy = _compute_cv_rollout(hist_local[:, :2], future_len=rollout_frames)
        context_feats, context_pad = _build_context_tensors(
            forecast=forecast,
            current_neighbor_id=str(neighbor["instance_id"]),
            history_frames=history_frames,
            max_context_neighbors=int(ckpt["max_context_neighbors"]),
            ref_translation=ref_translation,
            ref_yaw_deg=ref_yaw_deg,
        )

        with torch.no_grad():
            pred_local_xy = model(
                target_future_feats=torch.from_numpy(target_future_feats[None]).to(args.device),
                neighbor_history_feats=torch.from_numpy(neighbor_history_feats[None]).to(args.device),
                context_history_feats=torch.from_numpy(context_feats[None]).to(args.device),
                context_history_pad_mask=torch.from_numpy(context_pad[None]).to(args.device),
                cv_future_xy=torch.from_numpy(cv_future_xy[None]).to(args.device),
            )[0].detach().cpu().numpy()

        pred_local_xyz = np.concatenate(
            [pred_local_xy, np.full((pred_local_xy.shape[0], 1), hist_world[-1, 2], dtype=np.float32)],
            axis=1,
        )
        pred_world_xyz = _local_to_world(pred_local_xyz, ref_translation, ref_yaw_deg).astype(np.float64)
        pred_world_xyz[:, 2] = hist_world[-1, 2]
        if target_world.shape[0] > rollout_frames:
            fallback_tail = None
            if neighbor.get("predicted_positions_xyz"):
                fallback_tail = np.asarray(neighbor["predicted_positions_xyz"], dtype=np.float64)[rollout_frames:]
            if fallback_tail is None or fallback_tail.shape[0] != target_world.shape[0] - rollout_frames:
                fallback_tail = np.repeat(pred_world_xyz[-1:, :], target_world.shape[0] - rollout_frames, axis=0)
            pred_world_xyz = np.concatenate([pred_world_xyz, fallback_tail], axis=0)
        pred_yaw_deg = _compute_heading_deg_from_positions(
            pred_world_xyz,
            fallback_yaw_deg=float(hist_yaw[-1]),
        )

        learned_min_dist = float(
            np.linalg.norm(pred_world_xyz[:rollout_frames, :2] - target_world[:rollout_frames, :2], axis=1).min()
        )
        final_world_xyz = pred_world_xyz
        final_yaw_deg = pred_yaw_deg
        final_min_dist = learned_min_dist
        final_mode = "wayformer_response"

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
                    final_yaw_deg = _compute_heading_deg_from_positions(
                        final_world_xyz,
                        fallback_yaw_deg=float(hist_yaw[-1]),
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
