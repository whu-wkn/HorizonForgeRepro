import argparse
import json
import os

import numpy as np
import torch

from horizonforge_repro.forecasting.counterphys_affected_agent_selector import (
    CounterPhysAffectedAgentSelector,
    build_control_feats,
    compute_xy_features as compute_selector_xy_features,
)
from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    summarize_forecast_interactions,
)
from horizonforge_repro.forecasting.counterphys_joint_scene_model import (
    CounterPhysJointSceneModel,
    compute_cv_rollout,
    compute_heading_deg_from_positions,
    compute_xy_features,
    local_to_world,
    world_to_local,
)


def _pad_future(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[0] >= target_len:
        return arr[:target_len]
    if arr.shape[0] == 0:
        return np.zeros((target_len, arr.shape[1]), dtype=arr.dtype)
    pad = np.repeat(arr[-1:, :], target_len - arr.shape[0], axis=0)
    return np.concatenate([arr, pad], axis=0)


def _pad_history(arr: np.ndarray, target_len: int) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.shape[0] >= target_len:
        return arr[-target_len:]
    if arr.shape[0] == 0:
        return np.zeros((target_len, arr.shape[1]), dtype=arr.dtype)
    pad = np.repeat(arr[:1], target_len - arr.shape[0], axis=0)
    return np.concatenate([pad, arr], axis=0)


def _compute_speed_mps(positions_xyz: np.ndarray, fps: float) -> np.ndarray:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float32)
    speed = np.zeros((positions_xyz.shape[0],), dtype=np.float32)
    if positions_xyz.shape[0] > 1:
        step_m = np.linalg.norm(np.diff(positions_xyz[:, :2], axis=0), axis=1)
        speed[1:] = step_m * float(fps)
        speed[0] = speed[1]
    return speed


def _compute_heading_from_positions_xy(positions_xy: np.ndarray) -> np.ndarray:
    positions_xy = np.asarray(positions_xy, dtype=np.float32)
    yaw_deg = np.zeros((positions_xy.shape[0],), dtype=np.float32)
    if positions_xy.shape[0] < 2:
        return yaw_deg
    diffs = np.zeros((positions_xy.shape[0], 2), dtype=np.float32)
    diffs[0] = positions_xy[1] - positions_xy[0]
    diffs[1:] = positions_xy[1:] - positions_xy[:-1]
    for i, (dx, dy) in enumerate(diffs):
        if abs(float(dx)) + abs(float(dy)) > 1e-6:
            yaw_deg[i] = np.degrees(np.arctan2(float(dy), float(dx)))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply scene-level conditional joint interaction model to CounterPhys forecast.")
    parser.add_argument("--forecast_json", required=True)
    parser.add_argument("--response_ckpt", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--safe_distance_m", type=float, default=4.5)
    parser.add_argument("--selector_ckpt", default="")
    parser.add_argument("--selector_threshold", type=float, default=0.5)
    parser.add_argument("--selector_topk", type=int, default=0)
    parser.add_argument("--selector_force_at_least_one", action="store_true")
    parser.add_argument("--selector_gate_intervention_distance_m", type=float, default=12.0)
    parser.add_argument("--selector_gate_clearance_drop_m", type=float, default=1.0)
    args = parser.parse_args()

    with open(args.forecast_json, "r", encoding="utf-8") as f:
        forecast = json.load(f)
    ckpt = torch.load(args.response_ckpt, map_location="cpu")
    model = CounterPhysJointSceneModel(
        history_frames=int(ckpt["history_frames"]),
        future_frames=int(ckpt["future_frames"]),
        feature_dim=int(ckpt.get("feature_dim", 6)),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_heads=int(ckpt.get("num_heads", 4)),
        num_layers=int(ckpt.get("num_layers", 3)),
        dropout=float(ckpt.get("dropout", 0.1)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(torch.device(args.device))

    history_frames = int(ckpt["history_frames"])
    future_frames = int(ckpt["future_frames"])
    max_neighbors = int(ckpt.get("max_neighbors", 8))

    target_world = np.asarray(forecast["target_agent"]["world_positions_xyz"], dtype=np.float32)
    target_yaw_world = np.asarray(forecast["target_agent"]["yaw_deg"], dtype=np.float32)
    logged_target_world = np.asarray(
        forecast["target_agent"].get("logged_world_positions_xyz", forecast["target_agent"]["world_positions_xyz"]),
        dtype=np.float32,
    )
    logged_target_yaw_world = np.asarray(
        forecast["target_agent"].get("logged_yaw_deg", forecast["target_agent"]["yaw_deg"]),
        dtype=np.float32,
    )
    full_len = target_world.shape[0]
    rollout_frames = min(future_frames, full_len)
    ref_translation = target_world[0].copy()
    ref_yaw_deg = float(target_yaw_world[0])
    target_local_xyz = world_to_local(target_world[:rollout_frames], ref_translation, ref_yaw_deg)
    logged_target_local_xyz = world_to_local(logged_target_world[:rollout_frames], ref_translation, ref_yaw_deg)
    target_future_xy = _pad_future(target_local_xyz[:, :2], future_frames)
    logged_target_future_xy = _pad_future(logged_target_local_xyz[:, :2], future_frames)
    target_future_yaw = _pad_future(
        (target_yaw_world[:rollout_frames] - ref_yaw_deg)[:, None],
        future_frames,
    )[:, 0]
    logged_target_future_yaw = _pad_future(
        (logged_target_yaw_world[:rollout_frames] - ref_yaw_deg)[:, None],
        future_frames,
    )[:, 0]
    target_future_feats = compute_xy_features(target_future_xy, target_future_yaw)
    target_speed_mps = _pad_future(
        np.asarray(forecast["target_agent"].get("speed_mps", [0.0] * rollout_frames), dtype=np.float32).reshape(-1, 1),
        future_frames,
    )[:, 0]
    logged_target_speed_mps = _pad_future(
        np.asarray(
            forecast["target_agent"].get("logged_speed_mps", forecast["target_agent"].get("speed_mps", [0.0] * rollout_frames)),
            dtype=np.float32,
        ).reshape(-1, 1),
        future_frames,
    )[:, 0]

    selector = None
    selector_threshold = float(args.selector_threshold)
    selector_topk = max(0, int(args.selector_topk))
    selector_gate_intervention_distance_m = float(args.selector_gate_intervention_distance_m)
    selector_gate_clearance_drop_m = float(args.selector_gate_clearance_drop_m)
    if args.selector_ckpt:
        selector_ckpt = torch.load(args.selector_ckpt, map_location="cpu")
        selector = CounterPhysAffectedAgentSelector(
            control_dim=int(selector_ckpt.get("control_dim", 10)),
            history_dim=int(selector_ckpt.get("history_dim", 7)),
            scalar_dim=int(selector_ckpt.get("scalar_dim", 9)),
            hidden_dim=int(selector_ckpt["hidden_dim"]),
            dropout=float(selector_ckpt.get("dropout", 0.1)),
        )
        selector.load_state_dict(selector_ckpt["model_state_dict"])
        selector.eval().to(torch.device(args.device))
        selector_control_feats = build_control_feats(
            logged_xy=logged_target_future_xy,
            intervention_xy=target_future_xy,
            logged_yaw_deg=logged_target_future_yaw,
            intervention_yaw_deg=target_future_yaw,
            logged_speed_mps=logged_target_speed_mps,
            intervention_speed_mps=target_speed_mps,
        )
        selector_control_feats = _pad_future(selector_control_feats, future_frames)
    else:
        selector_control_feats = None

    scored = []
    for original_idx, neighbor in enumerate(forecast.get("neighbors", [])):
        hist_world = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float32)
        hist_yaw = np.asarray(neighbor.get("history_yaw_deg", []), dtype=np.float32)
        if hist_world.shape[0] == 0:
            fallback_world = np.asarray(neighbor.get("original_positions_xyz", []), dtype=np.float32)
            if fallback_world.shape[0] == 0:
                continue
            hist_world = _pad_history(fallback_world[: min(history_frames, fallback_world.shape[0])], history_frames)
            hist_yaw = _compute_heading_from_positions_xy(hist_world[:, :2]) + ref_yaw_deg
        else:
            hist_world = _pad_history(hist_world, history_frames)
            if hist_yaw.shape[0] == 0:
                hist_yaw = _compute_heading_from_positions_xy(hist_world[:, :2]) + ref_yaw_deg
            else:
                hist_yaw = _pad_history(hist_yaw.reshape(-1, 1), history_frames)[:, 0]
        hist_local_xyz = world_to_local(hist_world, ref_translation, ref_yaw_deg)
        dist = float(np.linalg.norm(hist_local_xyz[-1, :2]))
        orig_world = np.asarray(neighbor.get("original_positions_xyz", []), dtype=np.float32)
        if orig_world.shape[0] == 0:
            orig_world = np.asarray(neighbor.get("predicted_positions_xyz", []), dtype=np.float32)
        orig_world = _pad_future(orig_world, future_frames)
        orig_local_xyz = world_to_local(orig_world[:future_frames], ref_translation, ref_yaw_deg)
        scored.append(
            {
                "dist": dist,
                "original_idx": original_idx,
                "neighbor": neighbor,
                "hist_world": hist_world,
                "hist_yaw": hist_yaw,
                "hist_local_xyz": hist_local_xyz,
                "orig_local_xyz": orig_local_xyz,
            }
        )
    scored.sort(key=lambda row: row["dist"])
    scored = scored[:max_neighbors]

    neighbor_history_feats = np.zeros((1, max_neighbors, history_frames, 6), dtype=np.float32)
    neighbor_cv_future_xy = np.zeros((1, max_neighbors, future_frames, 2), dtype=np.float32)
    neighbor_mask = np.zeros((1, max_neighbors), dtype=bool)
    selector_history_feats = np.zeros((1, max_neighbors, history_frames, 7), dtype=np.float32)
    selector_scalar_feats = np.zeros((1, max_neighbors, 9), dtype=np.float32)
    slot_to_meta = {}
    for slot, row in enumerate(scored):
        hist_local_xy = row["hist_local_xyz"][:, :2]
        hist_yaw_local = row["hist_yaw"] - ref_yaw_deg
        neighbor_history_feats[0, slot] = compute_xy_features(hist_local_xy, hist_yaw_local)
        neighbor_cv_future_xy[0, slot] = compute_cv_rollout(hist_local_xy, future_len=future_frames)
        neighbor_mask[0, slot] = True
        speed_mps = _compute_speed_mps(row["hist_world"], fps=float(forecast.get("fps", 10.0)))
        selector_history_feats[0, slot] = compute_selector_xy_features(
            hist_local_xy,
            hist_yaw_local,
            speed_mps,
        )
        current_distance_m = float(np.linalg.norm(hist_local_xy[-1]))
        cv_original_min_distance_m = float(
            np.linalg.norm(logged_target_future_xy - row["orig_local_xyz"][:, :2], axis=1).min()
        )
        cv_intervention_min_distance_m = float(
            np.linalg.norm(target_future_xy - row["orig_local_xyz"][:, :2], axis=1).min()
        )
        cv_clearance_drop_m = cv_original_min_distance_m - cv_intervention_min_distance_m
        target_plan_shift = np.linalg.norm(target_future_xy - logged_target_future_xy, axis=1)
        selector_scalar_feats[0, slot] = np.asarray(
            [
                hist_local_xy[-1, 0],
                hist_local_xy[-1, 1],
                current_distance_m,
                float(speed_mps[-1]),
                float(target_plan_shift[-1]),
                float(target_plan_shift.max()),
                cv_original_min_distance_m,
                cv_intervention_min_distance_m,
                cv_clearance_drop_m,
            ],
            dtype=np.float32,
        )
        row["current_distance_m"] = current_distance_m
        row["target_plan_shift_final_m"] = float(target_plan_shift[-1])
        row["target_plan_shift_max_m"] = float(target_plan_shift.max())
        row["cv_original_min_distance_m"] = cv_original_min_distance_m
        row["cv_intervention_min_distance_m"] = cv_intervention_min_distance_m
        row["cv_clearance_drop_m"] = cv_clearance_drop_m
        slot_to_meta[slot] = row

    with torch.no_grad():
        pred_xy = model(
            target_future_feats=torch.from_numpy(target_future_feats[None]).to(args.device),
            target_future_xy=torch.from_numpy(target_future_xy[None]).to(args.device),
            neighbor_history_feats=torch.from_numpy(neighbor_history_feats).to(args.device),
            neighbor_cv_future_xy=torch.from_numpy(neighbor_cv_future_xy).to(args.device),
            neighbor_mask=torch.from_numpy(neighbor_mask).to(args.device),
        )[0].detach().cpu().numpy()
        selector_probs = None
        if selector is not None:
            selector_logits = selector(
                control_feats=torch.from_numpy(selector_control_feats[None].repeat(max_neighbors, axis=0)[None, ...]).to(args.device)[0],
                candidate_history_feats=torch.from_numpy(selector_history_feats[0]).to(args.device),
                scalar_feats=torch.from_numpy(selector_scalar_feats[0]).to(args.device),
            )
            selector_probs = torch.sigmoid(selector_logits).detach().cpu().numpy()

    selected_slots: set[int] = set(slot_to_meta.keys())
    if selector_probs is not None:
        geometrically_eligible_slots = {
            slot
            for slot, row in slot_to_meta.items()
            if float(row["cv_intervention_min_distance_m"]) <= selector_gate_intervention_distance_m
            and float(row["cv_clearance_drop_m"]) >= selector_gate_clearance_drop_m
        }
        selected_slots = {
            slot
            for slot, prob in enumerate(selector_probs[: len(slot_to_meta)])
            if float(prob) >= selector_threshold and slot in geometrically_eligible_slots
        }
        if selector_topk > 0 and len(slot_to_meta) > 0:
            ranked = sorted(
                [
                    (slot, float(selector_probs[slot]))
                    for slot in slot_to_meta.keys()
                    if slot in geometrically_eligible_slots
                ],
                key=lambda item: item[1],
                reverse=True,
            )[:selector_topk]
            selected_slots.update(slot for slot, _ in ranked)
        if args.selector_force_at_least_one and not selected_slots and geometrically_eligible_slots:
            selected_slots = {
                max(geometrically_eligible_slots, key=lambda slot: float(selector_probs[slot]))
            }

    interaction_risk_distance_m = max(float(args.safe_distance_m) * 2.0, 6.0)
    updated_neighbors = []
    for original_idx, neighbor in enumerate(forecast.get("neighbors", [])):
        replacement = None
        for slot, row in slot_to_meta.items():
            if int(row["original_idx"]) == original_idx:
                replacement = dict(neighbor)
                if slot in selected_slots:
                    pred_local_xy = pred_xy[slot]
                    pred_local_xyz = np.concatenate(
                        [
                            pred_local_xy,
                            np.full((pred_local_xy.shape[0], 1), row["hist_world"][-1, 2], dtype=np.float32),
                        ],
                        axis=1,
                    )
                    pred_world_xyz = local_to_world(pred_local_xyz, ref_translation, ref_yaw_deg).astype(np.float64)
                    pred_world_xyz[:, 2] = row["hist_world"][-1, 2]
                    if full_len > future_frames:
                        fallback_tail = None
                        if neighbor.get("predicted_positions_xyz"):
                            fallback_tail = np.asarray(neighbor["predicted_positions_xyz"], dtype=np.float64)[future_frames:]
                        if fallback_tail is None or fallback_tail.shape[0] != full_len - future_frames:
                            fallback_tail = np.repeat(pred_world_xyz[-1:, :], full_len - future_frames, axis=0)
                        pred_world_xyz = np.concatenate([pred_world_xyz, fallback_tail], axis=0)
                    pred_yaw_deg = compute_heading_deg_from_positions(
                        pred_world_xyz,
                        fallback_yaw_deg=float(row["hist_yaw"][-1]),
                    )
                    replacement["predicted_positions_xyz"] = pred_world_xyz.tolist()
                    replacement["predicted_yaw_deg"] = pred_yaw_deg.tolist()
                    replacement["response_mode"] = "joint_scene_model_gated" if selector is not None else "joint_scene_model"
                if selector_probs is not None:
                    replacement["affected_agent_selector_prob"] = float(selector_probs[slot])
                    replacement["affected_agent_selected"] = bool(slot in selected_slots)
                    replacement["affected_agent_geometrically_eligible"] = bool(
                        float(row["cv_intervention_min_distance_m"]) <= selector_gate_intervention_distance_m
                        and float(row["cv_clearance_drop_m"]) >= selector_gate_clearance_drop_m
                    )
                    replacement["affected_agent_selector_metrics"] = {
                        "current_distance_m": float(row["current_distance_m"]),
                        "target_plan_shift_final_m": float(row["target_plan_shift_final_m"]),
                        "target_plan_shift_max_m": float(row["target_plan_shift_max_m"]),
                        "cv_original_min_distance_m": float(row["cv_original_min_distance_m"]),
                        "cv_intervention_min_distance_m": float(row["cv_intervention_min_distance_m"]),
                        "cv_clearance_drop_m": float(row["cv_clearance_drop_m"]),
                    }
                break
        if replacement is None:
            replacement = dict(neighbor)
        updated_neighbors.append(
            annotate_neighbor_interaction(
                replacement,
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
    forecast["joint_scene_model_meta"] = {
        "response_ckpt": os.path.abspath(args.response_ckpt),
        "history_frames": history_frames,
        "future_frames": future_frames,
        "predicted_neighbor_count": int(len(slot_to_meta)),
        "max_neighbors": max_neighbors,
    }
    if selector is not None:
        forecast["joint_scene_model_meta"]["selector_ckpt"] = os.path.abspath(args.selector_ckpt)
        forecast["joint_scene_model_meta"]["selector_threshold"] = selector_threshold
        forecast["joint_scene_model_meta"]["selector_topk"] = selector_topk
        forecast["joint_scene_model_meta"]["selector_gate_intervention_distance_m"] = selector_gate_intervention_distance_m
        forecast["joint_scene_model_meta"]["selector_gate_clearance_drop_m"] = selector_gate_clearance_drop_m
        forecast["joint_scene_model_meta"]["selected_neighbor_count"] = int(len(selected_slots))

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(forecast, f, indent=2)
    print(args.out_json)


if __name__ == "__main__":
    main()
