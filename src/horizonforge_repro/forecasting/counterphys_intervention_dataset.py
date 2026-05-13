from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


WOMD_FPS = 10.0
VEHICLE_TYPE_INDEX = 0


@dataclass(frozen=True)
class InterventionVariant:
    name: str
    kind: str
    dense_local_xyz: np.ndarray
    dense_local_yaw_deg: np.ndarray
    dense_speed_mps: np.ndarray
    sparse_anchor_indices: np.ndarray
    sparse_anchor_local_xyz: np.ndarray


def _wrap_angle_deg(angle_deg: np.ndarray | float) -> np.ndarray:
    return (np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _yaw_deg_to_rot(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.asarray([[c, -s], [s, c]], dtype=np.float64)


def world_to_local(points_world_xyz: np.ndarray, ref_translation_xyz: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    points_world_xyz = np.asarray(points_world_xyz, dtype=np.float64)
    ref_translation_xyz = np.asarray(ref_translation_xyz, dtype=np.float64)
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    out = np.zeros_like(points_world_xyz, dtype=np.float64)
    out[:, :2] = (points_world_xyz[:, :2] - ref_translation_xyz[None, :2]) @ rot
    out[:, 2] = points_world_xyz[:, 2] - float(ref_translation_xyz[2])
    return out


def _path_progress(path_xy: np.ndarray) -> np.ndarray:
    path_xy = np.asarray(path_xy, dtype=np.float64)
    progress = np.zeros((path_xy.shape[0],), dtype=np.float64)
    if path_xy.shape[0] > 1:
        progress[1:] = np.cumsum(np.linalg.norm(np.diff(path_xy, axis=0), axis=1))
    return progress


def _interpolate_by_progress(path_xyz: np.ndarray, query_progress: np.ndarray) -> np.ndarray:
    path_xyz = np.asarray(path_xyz, dtype=np.float64)
    query_progress = np.asarray(query_progress, dtype=np.float64)
    base_progress = _path_progress(path_xyz[:, :2])
    if path_xyz.shape[0] == 1 or float(base_progress[-1]) <= 1e-6:
        return np.repeat(path_xyz[:1], repeats=query_progress.shape[0], axis=0)

    clipped = np.clip(query_progress, 0.0, float(base_progress[-1]))
    out = np.zeros((query_progress.shape[0], path_xyz.shape[1]), dtype=np.float64)
    for axis in range(path_xyz.shape[1]):
        out[:, axis] = np.interp(clipped, base_progress, path_xyz[:, axis])
    return out


def _compute_normals(path_xy: np.ndarray) -> np.ndarray:
    path_xy = np.asarray(path_xy, dtype=np.float64)
    n = path_xy.shape[0]
    tangents = np.zeros((n, 2), dtype=np.float64)
    if n == 1:
        tangents[0] = np.asarray([1.0, 0.0], dtype=np.float64)
    else:
        tangents[0] = path_xy[1] - path_xy[0]
        tangents[-1] = path_xy[-1] - path_xy[-2]
        if n > 2:
            tangents[1:-1] = path_xy[2:] - path_xy[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-6, None)
    tangents = tangents / norms
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    return normals


def _compute_yaw_and_speed(positions_xyz: np.ndarray, fps: float = WOMD_FPS) -> tuple[np.ndarray, np.ndarray]:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float64)
    n = positions_xyz.shape[0]
    yaw_deg = np.zeros((n,), dtype=np.float64)
    if n > 1:
        diffs = np.zeros((n, 2), dtype=np.float64)
        diffs[0] = positions_xyz[1, :2] - positions_xyz[0, :2]
        diffs[1:] = positions_xyz[1:, :2] - positions_xyz[:-1, :2]
        for i, (dx, dy) in enumerate(diffs):
            if abs(float(dx)) + abs(float(dy)) > 1e-6:
                yaw_deg[i] = math.degrees(math.atan2(float(dy), float(dx)))
            elif i > 0:
                yaw_deg[i] = yaw_deg[i - 1]
    speed_mps = np.zeros((n,), dtype=np.float64)
    if n > 1:
        step_m = np.linalg.norm(np.diff(positions_xyz[:, :2], axis=0), axis=1)
        speed_mps[1:] = step_m * float(fps)
        speed_mps[0] = speed_mps[1]
    return _wrap_angle_deg(yaw_deg), speed_mps


def _sample_anchor_indices(future_steps: int, num_sparse_anchors: int) -> np.ndarray:
    if future_steps <= 0:
        raise ValueError("future_steps must be positive")
    num_sparse_anchors = max(2, min(int(num_sparse_anchors), int(future_steps)))
    indices = np.linspace(0, future_steps - 1, num_sparse_anchors, dtype=np.int64)
    indices[0] = 0
    indices[-1] = future_steps - 1
    return indices


def _make_speed_scaled_variant(
    name: str,
    path_local_xyz: np.ndarray,
    scale: float,
    anchor_indices: np.ndarray,
) -> InterventionVariant:
    progress = _path_progress(path_local_xyz[:, :2])
    dense_local_xyz = _interpolate_by_progress(path_local_xyz, progress * float(scale))
    dense_local_yaw_deg, dense_speed_mps = _compute_yaw_and_speed(dense_local_xyz)
    return InterventionVariant(
        name=name,
        kind="speed_scale",
        dense_local_xyz=dense_local_xyz,
        dense_local_yaw_deg=dense_local_yaw_deg,
        dense_speed_mps=dense_speed_mps,
        sparse_anchor_indices=anchor_indices,
        sparse_anchor_local_xyz=dense_local_xyz[anchor_indices],
    )


def _make_lateral_shift_variant(
    name: str,
    path_local_xyz: np.ndarray,
    offset_m: float,
    anchor_indices: np.ndarray,
    ramp_start_ratio: float = 0.25,
) -> InterventionVariant:
    dense_local_xyz = np.asarray(path_local_xyz, dtype=np.float64).copy()
    normals = _compute_normals(dense_local_xyz[:, :2])
    n = dense_local_xyz.shape[0]
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)
    start = int(max(0, min(n - 1, round(ramp_start_ratio * (n - 1)))))
    ramp[:start] = 0.0
    if start < n - 1:
        ramp[start:] = np.linspace(0.0, 1.0, n - start, dtype=np.float64)
    dense_local_xyz[:, :2] += normals * (float(offset_m) * ramp[:, None])
    dense_local_yaw_deg, dense_speed_mps = _compute_yaw_and_speed(dense_local_xyz)
    return InterventionVariant(
        name=name,
        kind="lateral_shift",
        dense_local_xyz=dense_local_xyz,
        dense_local_yaw_deg=dense_local_yaw_deg,
        dense_speed_mps=dense_speed_mps,
        sparse_anchor_indices=anchor_indices,
        sparse_anchor_local_xyz=dense_local_xyz[anchor_indices],
    )


def build_intervention_variants(
    target_future_local_xyz: np.ndarray,
    *,
    num_sparse_anchors: int = 4,
    speed_up_scale: float = 1.2,
    slow_down_scale: float = 0.8,
    lateral_shift_m: float = 0.75,
) -> list[InterventionVariant]:
    target_future_local_xyz = np.asarray(target_future_local_xyz, dtype=np.float64)
    if target_future_local_xyz.ndim != 2 or target_future_local_xyz.shape[0] == 0:
        raise ValueError("target_future_local_xyz must be a non-empty [T,3] array")
    anchor_indices = _sample_anchor_indices(target_future_local_xyz.shape[0], num_sparse_anchors)
    gt_yaw_deg, gt_speed_mps = _compute_yaw_and_speed(target_future_local_xyz)

    variants = [
        InterventionVariant(
            name="identity",
            kind="identity",
            dense_local_xyz=target_future_local_xyz.copy(),
            dense_local_yaw_deg=gt_yaw_deg,
            dense_speed_mps=gt_speed_mps,
            sparse_anchor_indices=anchor_indices,
            sparse_anchor_local_xyz=target_future_local_xyz[anchor_indices].copy(),
        ),
        _make_speed_scaled_variant("speed_up_1p2", target_future_local_xyz, speed_up_scale, anchor_indices),
        _make_speed_scaled_variant("slow_down_0p8", target_future_local_xyz, slow_down_scale, anchor_indices),
        _make_lateral_shift_variant("lateral_left_0p75", target_future_local_xyz, lateral_shift_m, anchor_indices),
        _make_lateral_shift_variant("lateral_right_0p75", target_future_local_xyz, -lateral_shift_m, anchor_indices),
    ]
    return variants


def _first_breach_time_s(distances_m: np.ndarray, threshold_m: float, fps: float = WOMD_FPS) -> float | None:
    idx = np.where(np.asarray(distances_m, dtype=np.float64) < float(threshold_m))[0]
    if idx.size == 0:
        return None
    return float(idx[0] / float(fps))


def _pairwise_distance_metrics(target_xyz: np.ndarray, actor_xyz: np.ndarray, risk_distance_m: float) -> dict[str, float | None]:
    target_xyz = np.asarray(target_xyz, dtype=np.float64)
    actor_xyz = np.asarray(actor_xyz, dtype=np.float64)
    same_time = np.linalg.norm(target_xyz[:, :2] - actor_xyz[:, :2], axis=1)
    min_idx = int(np.argmin(same_time))
    min_dist = float(same_time[min_idx])
    return {
        "same_time_min_distance_m": min_dist,
        "same_time_closest_step": min_idx,
        "first_risk_breach_t_s": _first_breach_time_s(same_time, risk_distance_m),
    }


def compute_pseudo_affected_label(
    *,
    target_logged_future_local_xyz: np.ndarray,
    target_intervention_local_xyz: np.ndarray,
    neighbor_future_local_xyz: np.ndarray,
    current_distance_to_target_m: float,
    risk_distance_m: float,
    neighborhood_radius_m: float,
    clearance_drop_threshold_m: float,
    same_time_drop_threshold_m: float,
    ttc_margin_s: float,
    affected_score_threshold: float,
) -> tuple[bool, float, dict[str, float | None]]:
    original_metrics = _pairwise_distance_metrics(
        target_logged_future_local_xyz,
        neighbor_future_local_xyz,
        risk_distance_m=risk_distance_m,
    )
    intervention_metrics = _pairwise_distance_metrics(
        target_intervention_local_xyz,
        neighbor_future_local_xyz,
        risk_distance_m=risk_distance_m,
    )

    original_min = float(original_metrics["same_time_min_distance_m"])
    intervention_min = float(intervention_metrics["same_time_min_distance_m"])
    clearance_drop_m = original_min - intervention_min
    same_time_drop_m = clearance_drop_m
    original_ttc_s = original_metrics["first_risk_breach_t_s"]
    intervention_ttc_s = intervention_metrics["first_risk_breach_t_s"]

    score = 0.0
    if float(current_distance_to_target_m) <= float(neighborhood_radius_m):
        score += 0.25
    if intervention_min < float(risk_distance_m):
        score += 1.0
    if clearance_drop_m >= float(clearance_drop_threshold_m):
        score += 1.0
    if same_time_drop_m >= float(same_time_drop_threshold_m):
        score += 1.0
    if intervention_ttc_s is not None and (
        original_ttc_s is None or intervention_ttc_s + float(ttc_margin_s) < original_ttc_s
    ):
        score += 1.0

    metrics = {
        "current_distance_to_target_m": float(current_distance_to_target_m),
        "original_same_time_min_distance_m": original_min,
        "intervention_same_time_min_distance_m": intervention_min,
        "clearance_drop_m": float(clearance_drop_m),
        "same_time_drop_m": float(same_time_drop_m),
        "original_first_risk_breach_t_s": None if original_ttc_s is None else float(original_ttc_s),
        "intervention_first_risk_breach_t_s": None if intervention_ttc_s is None else float(intervention_ttc_s),
    }
    return bool(score >= float(affected_score_threshold)), float(score), metrics


def _agent_type_name(agent_type_onehot: np.ndarray) -> str:
    agent_type_onehot = np.asarray(agent_type_onehot, dtype=bool)
    if agent_type_onehot.shape[0] >= 1 and bool(agent_type_onehot[0]):
        return "vehicle"
    if agent_type_onehot.shape[0] >= 2 and bool(agent_type_onehot[1]):
        return "pedestrian"
    if agent_type_onehot.shape[0] >= 3 and bool(agent_type_onehot[2]):
        return "cyclist"
    return "unknown"


def _as_int_list(indices: Iterable[int]) -> list[int]:
    return [int(x) for x in indices]


def export_counterphys_intervention_dataset(
    *,
    h5_path: str,
    out_jsonl: str,
    split_name: str = "",
    current_step: int = 10,
    history_steps: int = 11,
    future_steps: int = 30,
    max_episodes: int | None = None,
    targets_mode: str = "predict_only",
    max_candidate_agents: int = 16,
    neighborhood_radius_m: float = 45.0,
    risk_distance_m: float = 10.0,
    clearance_drop_threshold_m: float = 2.0,
    same_time_drop_threshold_m: float = 2.0,
    ttc_margin_s: float = 0.5,
    affected_score_threshold: float = 1.5,
    num_sparse_anchors: int = 4,
) -> dict[str, object]:
    if history_steps <= 0:
        raise ValueError("history_steps must be positive")
    if future_steps <= 0:
        raise ValueError("future_steps must be positive")
    if current_step - history_steps + 1 < 0:
        raise ValueError("history_steps exceeds current_step window")

    h5_path = str(Path(h5_path).resolve())
    out_path = Path(out_jsonl).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_records = 0
    num_targets = 0
    num_episodes_used = 0
    intervention_counter: dict[str, int] = {}

    with h5py.File(h5_path, "r") as hf, out_path.open("w", encoding="utf-8") as fout:
        episode_keys = sorted(hf.keys(), key=lambda x: int(x))
        if max_episodes is not None:
            episode_keys = episode_keys[: max(0, int(max_episodes))]

        for episode_key in episode_keys:
            ep = hf[episode_key]
            valid = np.asarray(ep["agent/valid"], dtype=bool)
            pos = np.asarray(ep["agent/pos"], dtype=np.float64)
            yaw_bbox = np.asarray(ep["agent/yaw_bbox"], dtype=np.float64).squeeze(-1)
            spd = np.asarray(ep["agent/spd"], dtype=np.float64).squeeze(-1)
            role = np.asarray(ep["agent/role"], dtype=bool)
            ag_type = np.asarray(ep["agent/type"], dtype=bool)
            object_id = np.asarray(ep["agent/object_id"], dtype=np.int64)

            t0 = int(current_step - history_steps + 1)
            t1 = int(current_step + future_steps + 1)
            if t1 > valid.shape[1]:
                continue

            target_candidates = []
            for agent_idx in range(valid.shape[0]):
                if not bool(ag_type[agent_idx, VEHICLE_TYPE_INDEX]):
                    continue
                if targets_mode == "predict_only" and not bool(role[agent_idx, 2]):
                    continue
                if not bool(valid[agent_idx, t0:t1].all()):
                    continue
                target_candidates.append(int(agent_idx))

            if not target_candidates:
                continue

            num_episodes_used += 1
            scenario_id = str(ep.attrs.get("scenario_id", f"episode_{episode_key}"))

            for target_idx in target_candidates:
                num_targets += 1
                ref_translation = pos[target_idx, current_step].copy()
                ref_yaw_deg = float(math.degrees(float(yaw_bbox[target_idx, current_step])))

                target_hist_world = pos[target_idx, t0 : current_step + 1]
                target_fut_world = pos[target_idx, current_step + 1 : current_step + future_steps + 1]
                target_logged_future_local = world_to_local(target_fut_world, ref_translation, ref_yaw_deg)
                target_logged_future_yaw = _wrap_angle_deg(
                    np.degrees(yaw_bbox[target_idx, current_step + 1 : current_step + future_steps + 1]) - ref_yaw_deg
                )
                target_logged_future_speed = spd[target_idx, current_step + 1 : current_step + future_steps + 1].astype(
                    np.float64
                )

                variants = build_intervention_variants(
                    target_logged_future_local,
                    num_sparse_anchors=num_sparse_anchors,
                )

                current_xy = pos[:, current_step, :2]
                target_current_xy = current_xy[target_idx]
                dists_now = np.linalg.norm(current_xy - target_current_xy[None, :], axis=1)
                candidate_indices = []
                for agent_idx in range(valid.shape[0]):
                    if agent_idx == target_idx:
                        continue
                    if not bool(ag_type[agent_idx, VEHICLE_TYPE_INDEX]):
                        continue
                    if not bool(valid[agent_idx, t0:t1].all()):
                        continue
                    if float(dists_now[agent_idx]) > float(neighborhood_radius_m):
                        continue
                    candidate_indices.append(int(agent_idx))
                candidate_indices.sort(key=lambda idx: float(dists_now[idx]))
                candidate_indices = candidate_indices[: max(0, int(max_candidate_agents))]
                if not candidate_indices:
                    continue

                for variant in variants:
                    agent_rows = []
                    num_affected = 0
                    for agent_idx in candidate_indices:
                        neighbor_future_world = pos[agent_idx, current_step + 1 : current_step + future_steps + 1]
                        neighbor_hist_world = pos[agent_idx, t0 : current_step + 1]
                        neighbor_current_local = world_to_local(
                            pos[agent_idx, current_step : current_step + 1],
                            ref_translation,
                            ref_yaw_deg,
                        )[0]
                        neighbor_hist_local = world_to_local(neighbor_hist_world, ref_translation, ref_yaw_deg)
                        neighbor_future_local = world_to_local(neighbor_future_world, ref_translation, ref_yaw_deg)
                        neighbor_hist_yaw_local = _wrap_angle_deg(
                            np.degrees(yaw_bbox[agent_idx, t0 : current_step + 1]) - ref_yaw_deg
                        ).astype(np.float64)
                        neighbor_future_yaw_local = _wrap_angle_deg(
                            np.degrees(yaw_bbox[agent_idx, current_step + 1 : current_step + future_steps + 1]) - ref_yaw_deg
                        ).astype(np.float64)
                        neighbor_hist_speed = spd[agent_idx, t0 : current_step + 1].astype(np.float64)
                        neighbor_future_speed = spd[agent_idx, current_step + 1 : current_step + future_steps + 1].astype(
                            np.float64
                        )
                        affected, score, metrics = compute_pseudo_affected_label(
                            target_logged_future_local_xyz=target_logged_future_local,
                            target_intervention_local_xyz=variant.dense_local_xyz,
                            neighbor_future_local_xyz=neighbor_future_local,
                            current_distance_to_target_m=float(np.linalg.norm(neighbor_current_local[:2])),
                            risk_distance_m=risk_distance_m,
                            neighborhood_radius_m=neighborhood_radius_m,
                            clearance_drop_threshold_m=clearance_drop_threshold_m,
                            same_time_drop_threshold_m=same_time_drop_threshold_m,
                            ttc_margin_s=ttc_margin_s,
                            affected_score_threshold=affected_score_threshold,
                        )
                        num_affected += int(affected)
                        agent_rows.append(
                            {
                                "agent_index": int(agent_idx),
                                "object_id": int(object_id[agent_idx]),
                                "type": _agent_type_name(ag_type[agent_idx]),
                                "role": {
                                    "sdc": bool(role[agent_idx, 0]),
                                    "interest": bool(role[agent_idx, 1]),
                                    "predict": bool(role[agent_idx, 2]),
                                },
                                "history_local_xyz": neighbor_hist_local.tolist(),
                                "history_local_yaw_deg": neighbor_hist_yaw_local.tolist(),
                                "history_speed_mps": neighbor_hist_speed.tolist(),
                                "future_local_xyz": neighbor_future_local.tolist(),
                                "future_local_yaw_deg": neighbor_future_yaw_local.tolist(),
                                "future_speed_mps": neighbor_future_speed.tolist(),
                                "pseudo_affected": bool(affected),
                                "pseudo_affected_score": float(score),
                                "metrics": metrics,
                            }
                        )

                    intervention_shift = np.linalg.norm(
                        variant.dense_local_xyz[:, :2] - target_logged_future_local[:, :2],
                        axis=1,
                    )
                    record = {
                        "h5_path": h5_path,
                        "split_name": split_name or Path(h5_path).stem,
                        "episode_idx": int(episode_key),
                        "scenario_id": scenario_id,
                        "current_step": int(current_step),
                        "history_steps": int(history_steps),
                        "future_steps": int(future_steps),
                        "target": {
                            "agent_index": int(target_idx),
                            "object_id": int(object_id[target_idx]),
                            "type": _agent_type_name(ag_type[target_idx]),
                            "role": {
                                "sdc": bool(role[target_idx, 0]),
                                "interest": bool(role[target_idx, 1]),
                                "predict": bool(role[target_idx, 2]),
                            },
                            "ref_world_translation_xyz": ref_translation.tolist(),
                            "ref_world_yaw_deg": float(ref_yaw_deg),
                            "logged_future_local_xyz": target_logged_future_local.tolist(),
                            "logged_future_local_yaw_deg": target_logged_future_yaw.tolist(),
                            "logged_future_speed_mps": target_logged_future_speed.tolist(),
                            "logged_history_world_xyz": target_hist_world.tolist(),
                        },
                        "intervention": {
                            "name": variant.name,
                            "kind": variant.kind,
                            "dense_target_future_local_xyz": variant.dense_local_xyz.tolist(),
                            "dense_target_future_local_yaw_deg": variant.dense_local_yaw_deg.tolist(),
                            "dense_target_future_speed_mps": variant.dense_speed_mps.tolist(),
                            "sparse_anchor_indices": _as_int_list(variant.sparse_anchor_indices.tolist()),
                            "sparse_anchor_local_xyz": variant.sparse_anchor_local_xyz.tolist(),
                        },
                        "candidate_agents": agent_rows,
                        "summary": {
                            "num_candidate_agents": int(len(agent_rows)),
                            "num_pseudo_affected": int(num_affected),
                            "target_plan_shift_final_m": float(intervention_shift[-1]) if intervention_shift.size else 0.0,
                            "target_plan_shift_max_m": float(intervention_shift.max()) if intervention_shift.size else 0.0,
                        },
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    num_records += 1
                    intervention_counter[variant.name] = intervention_counter.get(variant.name, 0) + 1

    summary = {
        "h5_path": h5_path,
        "out_jsonl": str(out_path),
        "split_name": split_name or Path(h5_path).stem,
        "current_step": int(current_step),
        "history_steps": int(history_steps),
        "future_steps": int(future_steps),
        "targets_mode": targets_mode,
        "max_candidate_agents": int(max_candidate_agents),
        "num_sparse_anchors": int(num_sparse_anchors),
        "num_episodes_used": int(num_episodes_used),
        "num_targets": int(num_targets),
        "num_records": int(num_records),
        "intervention_counts": intervention_counter,
    }
    summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
