from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np


def _as_xyz(points: Any) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.shape[1] < 3:
        pad = np.zeros((arr.shape[0], 3 - arr.shape[1]), dtype=np.float64)
        arr = np.concatenate([arr, pad], axis=1)
    return arr[:, :3]


def valid_position_mask(points_xyz: Any, eps: float = 1e-3) -> np.ndarray:
    points_xyz = _as_xyz(points_xyz)
    if points_xyz.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    finite = np.isfinite(points_xyz).all(axis=1)
    nonzero_xy = np.linalg.norm(points_xyz[:, :2], axis=1) >= float(eps)
    return finite & nonzero_xy


def fill_invalid_positions_with_previous(
    points_xyz: Any,
    *,
    valid_mask: Any | None = None,
    eps: float = 1e-3,
) -> tuple[np.ndarray, list[int]]:
    points_xyz = _as_xyz(points_xyz).copy()
    if valid_mask is None:
        valid = valid_position_mask(points_xyz, eps=eps)
    else:
        valid = np.asarray(valid_mask, dtype=bool).copy()
        if valid.shape[0] != points_xyz.shape[0]:
            raise ValueError(
                f"valid_mask length mismatch: {valid.shape[0]} vs {points_xyz.shape[0]}"
            )
        valid &= valid_position_mask(points_xyz, eps=eps)
    invalid_indices = np.where(~valid)[0].astype(int).tolist()
    if points_xyz.shape[0] == 0 or valid.all():
        return points_xyz, invalid_indices
    valid_indices = np.where(valid)[0]
    if valid_indices.size == 0:
        return points_xyz, invalid_indices

    first_valid = int(valid_indices[0])
    points_xyz[:first_valid] = points_xyz[first_valid]
    last = points_xyz[first_valid].copy()
    for idx in range(first_valid + 1, points_xyz.shape[0]):
        if valid[idx]:
            last = points_xyz[idx].copy()
        else:
            points_xyz[idx] = last
    return points_xyz, invalid_indices


def _path_progress_m(points_xyz: np.ndarray) -> np.ndarray:
    points_xyz = _as_xyz(points_xyz)
    if points_xyz.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    progress = np.zeros((points_xyz.shape[0],), dtype=np.float64)
    if points_xyz.shape[0] > 1:
        steps = np.linalg.norm(np.diff(points_xyz[:, :2], axis=0), axis=1)
        progress[1:] = np.cumsum(steps)
    return progress


def compute_pairwise_metrics(target_xyz: Any, actor_xyz: Any) -> dict[str, float | int]:
    target = _as_xyz(target_xyz)
    actor = _as_xyz(actor_xyz)
    n = min(target.shape[0], actor.shape[0])
    if n == 0:
        return {
            "num_frames": 0,
            "min_distance_m": float("nan"),
            "mean_distance_m": float("nan"),
            "closest_frame_idx": -1,
            "distance_start_m": float("nan"),
            "distance_end_m": float("nan"),
            "actor_total_progress_m": 0.0,
            "actor_progress_at_closest_m": 0.0,
            "actor_max_step_m": 0.0,
        }

    target = target[:n]
    actor = actor[:n]
    dists = np.linalg.norm(actor[:, :2] - target[:, :2], axis=1)
    actor_progress = _path_progress_m(actor)
    actor_steps = np.linalg.norm(np.diff(actor[:, :2], axis=0), axis=1) if n > 1 else np.zeros((0,), dtype=np.float64)
    closest_idx = int(np.argmin(dists))
    return {
        "num_frames": int(n),
        "min_distance_m": float(dists.min()),
        "mean_distance_m": float(dists.mean()),
        "closest_frame_idx": int(closest_idx),
        "distance_start_m": float(dists[0]),
        "distance_end_m": float(dists[-1]),
        "actor_total_progress_m": float(actor_progress[-1]),
        "actor_progress_at_closest_m": float(actor_progress[closest_idx]),
        "actor_max_step_m": float(actor_steps.max()) if actor_steps.size else 0.0,
    }


def classify_response_against_original(
    target_xyz: Any,
    original_xyz: Any,
    predicted_xyz: Any,
    *,
    risk_distance_m: float = 6.0,
    collision_distance_m: float = 3.0,
    min_clearance_gain_m: float = 0.5,
    progress_margin_m: float = 0.75,
    shift_threshold_m: float = 0.35,
) -> dict[str, Any]:
    target = _as_xyz(target_xyz)
    original = _as_xyz(original_xyz)
    predicted = _as_xyz(predicted_xyz)
    n = min(target.shape[0], original.shape[0], predicted.shape[0])
    if n == 0:
        return {
            "interaction_label": "unknown",
            "interaction_risk_level": "unknown",
            "interaction_metrics": {
                "num_frames": 0,
                "original_min_distance_m": float("nan"),
                "predicted_min_distance_m": float("nan"),
                "clearance_gain_m": float("nan"),
                "response_mean_shift_m": float("nan"),
                "response_final_shift_m": float("nan"),
                "response_max_shift_m": float("nan"),
                "progress_delta_final_m": float("nan"),
                "progress_delta_at_closest_m": float("nan"),
            },
        }

    target = target[:n]
    original = original[:n]
    predicted = predicted[:n]
    original_pair = compute_pairwise_metrics(target, original)
    predicted_pair = compute_pairwise_metrics(target, predicted)

    shift = np.linalg.norm(predicted[:, :2] - original[:, :2], axis=1)
    original_progress = _path_progress_m(original)
    predicted_progress = _path_progress_m(predicted)
    pred_closest_idx = int(predicted_pair["closest_frame_idx"])
    clearance_gain_m = float(predicted_pair["min_distance_m"] - original_pair["min_distance_m"])
    progress_delta_final_m = float(predicted_progress[-1] - original_progress[-1])
    progress_delta_at_closest_m = float(predicted_progress[pred_closest_idx] - original_progress[pred_closest_idx])
    response_mean_shift_m = float(shift.mean())
    response_final_shift_m = float(shift[-1])
    response_max_shift_m = float(shift.max())

    if float(predicted_pair["min_distance_m"]) < collision_distance_m:
        risk_level = "collision_risk"
    elif float(predicted_pair["min_distance_m"]) < risk_distance_m:
        risk_level = "interactive"
    else:
        risk_level = "clear"

    original_interactive = float(original_pair["min_distance_m"]) < risk_distance_m
    predicted_interactive = float(predicted_pair["min_distance_m"]) < risk_distance_m

    label = "keep"
    if (original_interactive or predicted_interactive) and (
        progress_delta_at_closest_m <= -progress_margin_m or progress_delta_final_m <= -(2.0 * progress_margin_m)
    ):
        label = "yield"
    elif clearance_gain_m >= min_clearance_gain_m and response_mean_shift_m >= shift_threshold_m:
        label = "avoid"
    elif progress_delta_final_m >= progress_margin_m and clearance_gain_m <= 0.25:
        label = "advance"

    metrics = {
        "num_frames": int(n),
        "original_min_distance_m": float(original_pair["min_distance_m"]),
        "predicted_min_distance_m": float(predicted_pair["min_distance_m"]),
        "clearance_gain_m": clearance_gain_m,
        "original_closest_frame_idx": int(original_pair["closest_frame_idx"]),
        "predicted_closest_frame_idx": pred_closest_idx,
        "original_total_progress_m": float(original_progress[-1]),
        "predicted_total_progress_m": float(predicted_progress[-1]),
        "progress_delta_final_m": progress_delta_final_m,
        "progress_delta_at_closest_m": progress_delta_at_closest_m,
        "response_mean_shift_m": response_mean_shift_m,
        "response_final_shift_m": response_final_shift_m,
        "response_max_shift_m": response_max_shift_m,
        "original_mean_distance_m": float(original_pair["mean_distance_m"]),
        "predicted_mean_distance_m": float(predicted_pair["mean_distance_m"]),
        "original_max_step_m": float(original_pair["actor_max_step_m"]),
        "predicted_max_step_m": float(predicted_pair["actor_max_step_m"]),
        "risk_distance_m": float(risk_distance_m),
        "collision_distance_m": float(collision_distance_m),
    }
    return {
        "interaction_label": label,
        "interaction_risk_level": risk_level,
        "interaction_metrics": metrics,
    }


def annotate_neighbor_interaction(
    neighbor: dict[str, Any],
    target_xyz: Any,
    *,
    risk_distance_m: float = 6.0,
    collision_distance_m: float = 3.0,
    min_clearance_gain_m: float = 0.5,
    progress_margin_m: float = 0.75,
    shift_threshold_m: float = 0.35,
) -> dict[str, Any]:
    original_xyz = neighbor.get("original_positions_xyz", [])
    predicted_xyz = neighbor.get("predicted_positions_xyz", original_xyz)
    annotated = classify_response_against_original(
        target_xyz=target_xyz,
        original_xyz=original_xyz,
        predicted_xyz=predicted_xyz,
        risk_distance_m=risk_distance_m,
        collision_distance_m=collision_distance_m,
        min_clearance_gain_m=min_clearance_gain_m,
        progress_margin_m=progress_margin_m,
        shift_threshold_m=shift_threshold_m,
    )
    out = dict(neighbor)
    out.update(annotated)
    metrics = annotated["interaction_metrics"]
    if np.isfinite(metrics["predicted_min_distance_m"]):
        out["min_distance_m"] = float(metrics["predicted_min_distance_m"])
    return out


def summarize_forecast_interactions(
    forecast: dict[str, Any],
    *,
    risk_distance_m: float = 6.0,
    collision_distance_m: float = 3.0,
) -> dict[str, Any]:
    target_xyz = forecast.get("target_agent", {}).get("world_positions_xyz", [])
    labels: Counter[str] = Counter()
    risks: Counter[str] = Counter()
    clearance_gains = []
    min_dists = []
    shifts = []
    progress_deltas = []
    annotated_neighbors = []

    for neighbor in forecast.get("neighbors", []):
        annotated = neighbor
        if "interaction_metrics" not in annotated:
            annotated = annotate_neighbor_interaction(
                neighbor,
                target_xyz=target_xyz,
                risk_distance_m=risk_distance_m,
                collision_distance_m=collision_distance_m,
            )
        annotated_neighbors.append(annotated)
        label = str(annotated.get("interaction_label", "unknown"))
        risk = str(annotated.get("interaction_risk_level", "unknown"))
        labels[label] += 1
        risks[risk] += 1
        metrics = annotated.get("interaction_metrics", {})
        for key, dest in (
            ("clearance_gain_m", clearance_gains),
            ("predicted_min_distance_m", min_dists),
            ("response_mean_shift_m", shifts),
            ("progress_delta_final_m", progress_deltas),
        ):
            value = metrics.get(key)
            if value is not None and np.isfinite(value):
                dest.append(float(value))

    return {
        "num_neighbors": int(len(annotated_neighbors)),
        "label_counts": dict(labels),
        "risk_counts": dict(risks),
        "interactive_neighbors": int(risks.get("interactive", 0) + risks.get("collision_risk", 0)),
        "collision_risk_neighbors": int(risks.get("collision_risk", 0)),
        "mean_clearance_gain_m": float(np.mean(clearance_gains)) if clearance_gains else float("nan"),
        "min_predicted_distance_m": float(np.min(min_dists)) if min_dists else float("nan"),
        "mean_response_shift_m": float(np.mean(shifts)) if shifts else float("nan"),
        "mean_progress_delta_final_m": float(np.mean(progress_deltas)) if progress_deltas else float("nan"),
    }
