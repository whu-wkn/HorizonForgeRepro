import argparse
import json
import math
import os
from typing import List, Tuple

import numpy as np
import torch

from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    summarize_forecast_interactions,
)
from horizonforge_repro.forecasting.counterphys_wayformer_official import (
    AGENT_FEAT_DIM,
    MAP_FEAT_DIM,
    Wayformer,
    _agent_features,
    _build_map_polyline_from_future,
    _world_to_local,
)


DEFAULT_VEHICLE_BOX = np.asarray([4.5, 1.8, 1.6], dtype=np.float32)
INVALID_POSITION_EPS = 1e-3


def _local_to_world(points_local: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(ref_yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return points_local @ rot.T + ref_translation[None, :]


def _compute_heading_deg_from_positions(positions_xyz: np.ndarray, fallback_yaw_deg: float = 0.0) -> np.ndarray:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float32)
    yaw_deg = np.full((positions_xyz.shape[0],), float(fallback_yaw_deg), dtype=np.float32)
    if positions_xyz.shape[0] < 2:
        return yaw_deg
    diffs = np.zeros((positions_xyz.shape[0], 2), dtype=np.float32)
    diffs[0] = positions_xyz[1, :2] - positions_xyz[0, :2]
    diffs[1:] = positions_xyz[1:, :2] - positions_xyz[:-1, :2]
    for i in range(positions_xyz.shape[0]):
        dx, dy = diffs[i]
        if abs(float(dx)) + abs(float(dy)) > 1e-6:
            yaw_deg[i] = math.degrees(math.atan2(float(dy), float(dx)))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


def _fill_invalid_positions_with_previous(positions_xyz: np.ndarray) -> tuple[np.ndarray, list[int]]:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float64).copy()
    finite = np.isfinite(positions_xyz).all(axis=1)
    nonzero_xy = np.linalg.norm(positions_xyz[:, :2], axis=1) >= INVALID_POSITION_EPS
    valid = finite & nonzero_xy
    invalid_indices = np.where(~valid)[0].astype(int).tolist()
    if valid.all() or positions_xyz.shape[0] == 0:
        return positions_xyz, invalid_indices
    valid_indices = np.where(valid)[0]
    if valid_indices.size == 0:
        return positions_xyz, invalid_indices

    first_valid = int(valid_indices[0])
    positions_xyz[:first_valid] = positions_xyz[first_valid]
    last = positions_xyz[first_valid].copy()
    for idx in range(first_valid + 1, positions_xyz.shape[0]):
        if valid[idx]:
            last = positions_xyz[idx].copy()
        else:
            positions_xyz[idx] = last
    return positions_xyz, invalid_indices


def _extend_after_model_horizon(
    learned_xyz: np.ndarray,
    original_xyz: np.ndarray,
    total_frames: int,
    tail_policy: str,
) -> np.ndarray:
    learned_xyz = np.asarray(learned_xyz, dtype=np.float64)
    original_filled, _ = _fill_invalid_positions_with_previous(original_xyz)
    if learned_xyz.shape[0] >= total_frames:
        return learned_xyz[:total_frames].copy()

    missing = total_frames - learned_xyz.shape[0]
    if learned_xyz.shape[0] == 0:
        return original_filled[:total_frames].copy()
    if tail_policy == "hold_last":
        tail = np.repeat(learned_xyz[-1:, :], missing, axis=0)
    elif tail_policy == "original":
        tail = original_filled[learned_xyz.shape[0] : total_frames]
        if tail.shape[0] != missing:
            tail = np.repeat(learned_xyz[-1:, :], missing, axis=0)
    elif tail_policy == "original_delta":
        tail_orig = original_filled[learned_xyz.shape[0] : total_frames]
        ref_idx = min(learned_xyz.shape[0] - 1, original_filled.shape[0] - 1)
        if tail_orig.shape[0] == missing and ref_idx >= 0:
            tail = learned_xyz[-1:, :] + (tail_orig - original_filled[ref_idx : ref_idx + 1])
        else:
            tail = np.repeat(learned_xyz[-1:, :], missing, axis=0)
    else:
        raise ValueError(f"unknown tail_policy: {tail_policy}")
    return np.concatenate([learned_xyz, tail], axis=0)


def _sanitize_response_positions(
    positions_xyz: np.ndarray,
    original_xyz: np.ndarray,
    max_step_m: float,
) -> tuple[np.ndarray, dict]:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float64)
    original_filled, invalid_original = _fill_invalid_positions_with_previous(original_xyz)
    cleaned, invalid_predicted = _fill_invalid_positions_with_previous(positions_xyz)
    pred_invalid = set(invalid_predicted)
    reverted_invalid_to_original = []
    for idx in pred_invalid:
        if idx < original_filled.shape[0]:
            cleaned[idx] = original_filled[idx]
            reverted_invalid_to_original.append(int(idx))

    jumps = np.linalg.norm(np.diff(cleaned[:, :2], axis=0), axis=1) if cleaned.shape[0] > 1 else np.asarray([])
    large_jump_indices = np.where(jumps > max_step_m)[0].astype(int).tolist()
    reverted_all = False
    if large_jump_indices:
        cleaned = original_filled[: cleaned.shape[0]].copy()
        reverted_all = True
        jumps = np.linalg.norm(np.diff(cleaned[:, :2], axis=0), axis=1) if cleaned.shape[0] > 1 else np.asarray([])

    diagnostics = {
        "invalid_original_indices": invalid_original,
        "invalid_predicted_indices": invalid_predicted,
        "invalid_predicted_reverted_to_original": reverted_invalid_to_original,
        "large_jump_indices": large_jump_indices,
        "max_step_m": float(jumps.max()) if jumps.size else 0.0,
        "large_jump_threshold_m": float(max_step_m),
        "reverted_to_original_due_to_large_jump": bool(reverted_all),
    }
    return cleaned, diagnostics


def _select_context_neighbors(
    forecast: dict,
    current_neighbor_id: str,
    history_frames: int,
    max_context_neighbors: int,
    responder_last_xy: np.ndarray,
) -> List[dict]:
    scored: List[Tuple[float, dict]] = []
    for neighbor in forecast.get("neighbors", []):
        if str(neighbor["instance_id"]) == str(current_neighbor_id):
            continue
        hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
        if hist_world.shape[0] < history_frames:
            continue
        dist = float(np.linalg.norm(hist_world[-1, :2] - responder_last_xy))
        scored.append((dist, neighbor))
    scored.sort(key=lambda x: x[0])
    return [item[1] for item in scored[:max_context_neighbors]]


def _build_wayformer_input(
    forecast: dict,
    current_neighbor: dict,
    history_frames: int,
    future_frames: int,
    max_agents: int,
    map_points: int,
    target_box_xyz: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    hist_world = np.asarray(current_neighbor.get("history_positions_xyz", []), dtype=np.float32)
    hist_yaw = np.asarray(current_neighbor.get("history_yaw_deg", []), dtype=np.float32)
    hist_world = hist_world[-history_frames:]
    hist_yaw = hist_yaw[-history_frames:]

    ref_translation = hist_world[-1].copy()
    ref_yaw_deg = float(hist_yaw[-1])

    target_world = np.asarray(forecast["target_agent"]["world_positions_xyz"], dtype=np.float32)[:future_frames]
    target_yaw = np.asarray(forecast["target_agent"]["yaw_deg"], dtype=np.float32)[:future_frames]
    rollout_frames = min(future_frames, target_world.shape[0])

    target_future_local = _world_to_local(target_world[:rollout_frames], ref_translation, ref_yaw_deg)
    target_future_yaw_local = target_yaw[:rollout_frames] - ref_yaw_deg
    if target_future_local.shape[0] < history_frames:
        pad = history_frames - target_future_local.shape[0]
        target_cond_local = np.pad(target_future_local, ((0, pad), (0, 0)), mode="edge")
        target_cond_yaw = np.pad(target_future_yaw_local, (0, pad), mode="edge")
    else:
        target_cond_local = target_future_local[:history_frames]
        target_cond_yaw = target_future_yaw_local[:history_frames]
    target_cond_box = np.repeat(target_box_xyz[None, :], history_frames, axis=0)

    obj_trajs = np.zeros((max_agents, history_frames, AGENT_FEAT_DIM), dtype=np.float32)
    obj_mask = np.zeros((max_agents, history_frames), dtype=bool)

    center_hist_local = _world_to_local(hist_world, ref_translation, ref_yaw_deg)
    center_hist_yaw_local = hist_yaw - ref_yaw_deg
    center_box = np.repeat(DEFAULT_VEHICLE_BOX[None, :], history_frames, axis=0)
    obj_trajs[0] = _agent_features(center_hist_local, center_hist_yaw_local, center_box)
    obj_mask[0] = True

    obj_trajs[1] = _agent_features(target_cond_local, target_cond_yaw, target_cond_box)
    obj_mask[1] = True

    responder_last_xy = hist_world[-1, :2]
    context_neighbors = _select_context_neighbors(
        forecast=forecast,
        current_neighbor_id=str(current_neighbor["instance_id"]),
        history_frames=history_frames,
        max_context_neighbors=max_agents - 2,
        responder_last_xy=responder_last_xy,
    )
    for slot, neighbor in enumerate(context_neighbors, start=2):
        other_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)[-history_frames:]
        other_yaw = np.asarray(neighbor.get("history_yaw_deg", []), dtype=np.float32)[-history_frames:]
        if other_world.shape[0] < history_frames:
            continue
        other_local = _world_to_local(other_world, ref_translation, ref_yaw_deg)
        other_yaw_local = other_yaw - ref_yaw_deg
        other_box = np.repeat(DEFAULT_VEHICLE_BOX[None, :], history_frames, axis=0)
        obj_trajs[slot] = _agent_features(other_local, other_yaw_local, other_box)
        obj_mask[slot] = True

    map_polylines, map_mask = _build_map_polyline_from_future(target_future_local, num_points=map_points)
    dummy_gt = np.zeros((future_frames, 2), dtype=np.float32)
    dummy_gt_mask = np.ones((future_frames,), dtype=bool)

    batch = {
        "batch_size": 1,
        "input_dict": {
            "scenario_id": [f"{forecast.get('task_type', 'counterphys')}_{current_neighbor['instance_id']}"],
            "obj_trajs": torch.from_numpy(obj_trajs[None]),
            "obj_trajs_mask": torch.from_numpy(obj_mask[None]),
            "track_index_to_predict": torch.from_numpy(np.asarray([0], dtype=np.int64)),
            "map_polylines": torch.from_numpy(map_polylines[None]),
            "map_polylines_mask": torch.from_numpy(map_mask[None]),
            "center_gt_trajs": torch.from_numpy(dummy_gt[None]),
            "center_gt_trajs_mask": torch.from_numpy(dummy_gt_mask[None]),
            "center_gt_final_valid_idx": torch.from_numpy(np.asarray([future_frames - 1], dtype=np.int64)),
            "center_objects_id": [str(current_neighbor["instance_id"])],
            "center_objects_type": np.asarray([1], dtype=np.int64),
            "center_objects_world": torch.zeros((1, 7), dtype=torch.float32),
            "center_gt_trajs_src": torch.from_numpy(
                np.concatenate([center_hist_local[:, :2], np.zeros((future_frames, 2), dtype=np.float32)], axis=0)[None]
            ),
            "dataset_name": ["counterphys"],
            "map_center": torch.zeros((1, 3), dtype=torch.float32),
            "scene_id": [forecast.get("scene_id", "")],
            "target_instance_id": [str(forecast.get("target_instance_id", "inserted"))],
            "response_instance_id": [str(current_neighbor["instance_id"])],
            "context_neighbor_ids": np.asarray([[]], dtype=object),
        },
    }
    return batch, ref_translation, np.asarray([ref_yaw_deg], dtype=np.float32), target_world


def _move_input_dict(input_dict: dict, device: torch.device) -> dict:
    out = {}
    for k, v in input_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply official UniTraj Wayformer to CounterPhys forecast.")
    parser.add_argument("--forecast_json", required=True)
    parser.add_argument("--response_ckpt", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--safe_distance_m", type=float, default=4.5)
    parser.add_argument("--target_box_lwh", nargs=3, type=float, default=[4.5, 1.8, 1.6])
    parser.add_argument(
        "--tail_policy",
        choices=["hold_last", "original", "original_delta"],
        default="original_delta",
        help="How to extend neighbor responses beyond the model horizon.",
    )
    parser.add_argument(
        "--neighbor_yaw_policy",
        choices=["keep_original", "heading"],
        default="keep_original",
        help="keep_original avoids overriding OmniRe dynamic-object orientation; heading derives yaw from predicted positions.",
    )
    parser.add_argument("--max_step_m", type=float, default=5.0)
    args = parser.parse_args()

    forecast = json.load(open(args.forecast_json, "r", encoding="utf-8"))
    ckpt = torch.load(args.response_ckpt, map_location="cpu")
    config = dict(ckpt["config"])
    device = torch.device(args.device)

    model = Wayformer(config).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    history_frames = int(config["past_len"])
    future_frames = int(config["future_len"])
    max_agents = int(config["max_num_agents"])
    map_points = int(config["max_points_per_lane"])
    target_box_xyz = np.asarray(args.target_box_lwh, dtype=np.float32)
    interaction_risk_distance_m = max(float(args.safe_distance_m) * 2.0, 6.0)

    target_world_full = np.asarray(forecast["target_agent"]["world_positions_xyz"], dtype=np.float32)
    updated_neighbors = []
    for neighbor in forecast.get("neighbors", []):
        hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
        hist_yaw = np.asarray(neighbor.get("history_yaw_deg", []), dtype=np.float32)
        if hist_world.shape[0] < history_frames or hist_yaw.shape[0] < history_frames:
            updated_neighbors.append(neighbor)
            continue

        batch, ref_translation, ref_yaw_deg_arr, target_world = _build_wayformer_input(
            forecast=forecast,
            current_neighbor=neighbor,
            history_frames=history_frames,
            future_frames=future_frames,
            max_agents=max_agents,
            map_points=map_points,
            target_box_xyz=target_box_xyz,
        )
        batch["input_dict"] = _move_input_dict(batch["input_dict"], device)

        with torch.no_grad():
            output, _ = model(batch)
        mode_probs = output["predicted_probability"][0].detach().cpu().numpy()
        pred = output["predicted_trajectory"][0].detach().cpu().numpy()
        mode_idx = int(np.argmax(mode_probs))
        pred_local_xy = pred[mode_idx, :, :2]

        pred_local_xyz = np.concatenate(
            [pred_local_xy, np.full((pred_local_xy.shape[0], 1), hist_world[-1, 2], dtype=np.float32)],
            axis=1,
        )
        ref_yaw_deg = float(ref_yaw_deg_arr[0])
        pred_world_xyz = _local_to_world(pred_local_xyz, ref_translation, ref_yaw_deg).astype(np.float64)
        pred_world_xyz[:, 2] = hist_world[-1, 2]
        original_world_xyz = np.asarray(neighbor.get("original_positions_xyz", []), dtype=np.float64)
        if original_world_xyz.shape[0] == 0 and neighbor.get("predicted_positions_xyz"):
            original_world_xyz = np.asarray(neighbor["predicted_positions_xyz"], dtype=np.float64)
        pred_world_xyz = _extend_after_model_horizon(
            learned_xyz=pred_world_xyz,
            original_xyz=original_world_xyz,
            total_frames=target_world_full.shape[0],
            tail_policy=args.tail_policy,
        )
        pred_world_xyz, pred_diagnostics = _sanitize_response_positions(
            pred_world_xyz,
            original_world_xyz,
            max_step_m=args.max_step_m,
        )

        learned_min_dist = float(
            np.linalg.norm(
                pred_world_xyz[: target_world_full.shape[0], :2] - target_world_full[: pred_world_xyz.shape[0], :2],
                axis=1,
            ).min()
        )
        final_world_xyz = pred_world_xyz
        final_min_dist = learned_min_dist
        final_mode = f"wayformer_official_mode{mode_idx}"
        final_diagnostics = {
            "selected_mode": int(mode_idx),
            "mode_probability": float(mode_probs[mode_idx]),
            "tail_policy": args.tail_policy,
            "neighbor_yaw_policy": args.neighbor_yaw_policy,
            "learned": pred_diagnostics,
        }

        fallback_positions = neighbor.get("predicted_positions_xyz")
        if fallback_positions:
            fallback_world_xyz = np.asarray(fallback_positions, dtype=np.float64)
            fallback_world_xyz = _extend_after_model_horizon(
                learned_xyz=fallback_world_xyz,
                original_xyz=original_world_xyz,
                total_frames=target_world_full.shape[0],
                tail_policy=args.tail_policy,
            )
            fallback_world_xyz, fallback_diagnostics = _sanitize_response_positions(
                fallback_world_xyz,
                original_world_xyz,
                max_step_m=args.max_step_m,
            )
            fallback_min_dist = float(
                np.linalg.norm(
                    fallback_world_xyz[: target_world_full.shape[0], :2] - target_world_full[: fallback_world_xyz.shape[0], :2],
                    axis=1,
                ).min()
            )
            if learned_min_dist < args.safe_distance_m and fallback_min_dist > learned_min_dist:
                final_world_xyz = fallback_world_xyz
                final_min_dist = fallback_min_dist
                final_mode = f"fallback_{neighbor.get('response_mode', 'rule')}"
                final_diagnostics["fallback"] = fallback_diagnostics
                final_diagnostics["used_fallback"] = True
            else:
                final_diagnostics["used_fallback"] = False

        updated = dict(neighbor)
        updated["predicted_positions_xyz"] = final_world_xyz.tolist()
        if args.neighbor_yaw_policy == "heading":
            final_yaw_deg = _compute_heading_deg_from_positions(
                final_world_xyz, fallback_yaw_deg=float(hist_yaw[-1])
            )
            updated["predicted_yaw_deg"] = final_yaw_deg.tolist()
        else:
            updated.pop("predicted_yaw_deg", None)
        updated["min_distance_m"] = final_min_dist
        updated["response_mode"] = final_mode
        updated["response_diagnostics"] = final_diagnostics
        updated_neighbors.append(
            annotate_neighbor_interaction(
                updated,
                target_xyz=target_world_full,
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
