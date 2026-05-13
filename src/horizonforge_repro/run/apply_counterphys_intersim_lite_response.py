#!/usr/bin/env python3
"""InterSim-inspired response adapter for CounterPhys forecasts.

This is not the official InterSim simulator.  It is a short-term adapter that
uses InterSim's core interaction idea: detect target-env conflicts, make the
environment agent yield before the conflict point, then resume along its
original route.  The official InterSim path still needs WOMD tfexample data and
M2I predictor weights.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    classify_response_against_original,
    fill_invalid_positions_with_previous,
    summarize_forecast_interactions,
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _xyz(points: list[list[float]]) -> np.ndarray:
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected Nx3 points, got {arr.shape}")
    return arr[:, :3]


def _cumdist(points_xy: np.ndarray) -> np.ndarray:
    if len(points_xy) == 0:
        return np.zeros(0, dtype=float)
    out = np.zeros(len(points_xy), dtype=float)
    if len(points_xy) > 1:
        out[1:] = np.cumsum(np.linalg.norm(np.diff(points_xy, axis=0), axis=1))
    return out


def _interp_path(points_xyz: np.ndarray, s_ref: np.ndarray, s_query: np.ndarray) -> np.ndarray:
    if len(points_xyz) == 0:
        return points_xyz
    if len(points_xyz) == 1 or float(s_ref[-1]) <= 1e-6:
        return np.repeat(points_xyz[:1], len(s_query), axis=0)
    out = np.zeros((len(s_query), 3), dtype=float)
    for dim in range(3):
        out[:, dim] = np.interp(s_query, s_ref, points_xyz[:, dim])
    return out


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _compute_heading_deg(points_xyz: np.ndarray, fallback_yaw_deg: float = 0.0) -> np.ndarray:
    yaw_deg = np.full((len(points_xyz),), float(fallback_yaw_deg), dtype=float)
    if len(points_xyz) < 2:
        return yaw_deg
    diffs = np.zeros((len(points_xyz), 2), dtype=float)
    diffs[0] = points_xyz[1, :2] - points_xyz[0, :2]
    diffs[1:] = points_xyz[1:, :2] - points_xyz[:-1, :2]
    for i, (dx, dy) in enumerate(diffs):
        if abs(dx) + abs(dy) > 1e-6:
            yaw_deg[i] = float(np.degrees(np.arctan2(dy, dx)))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


def _apply_yield_stop_resume(
    original_xyz: np.ndarray,
    conflict_idx: int,
    *,
    brake_frames: int,
    stop_margin_frames: int,
    hold_frames: int,
    resume_speedup: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = len(original_xyz)
    if n < 2:
        return original_xyz.copy(), {"fallback": "too_few_points"}

    s_orig = _cumdist(original_xyz[:, :2])
    brake_start = max(0, conflict_idx - stop_margin_frames - brake_frames)
    stop_idx = max(0, min(n - 1, conflict_idx - stop_margin_frames))
    release_idx = max(stop_idx + 1, min(n - 1, conflict_idx + hold_frames))
    stop_s = s_orig[stop_idx]

    s_new = s_orig.copy()
    if stop_idx > brake_start:
        alpha = _smoothstep(np.linspace(0.0, 1.0, stop_idx - brake_start + 1))
        start_s = s_orig[brake_start]
        # Decelerate smoothly until progress reaches stop_s.
        s_new[brake_start : stop_idx + 1] = (1.0 - alpha) * start_s + alpha * stop_s

    s_new[stop_idx:release_idx] = stop_s

    avg_step = float(np.median(np.diff(s_orig))) if len(s_orig) > 1 else 0.0
    avg_step = max(avg_step, 0.01)
    resume_step = avg_step * resume_speedup
    for t in range(release_idx, n):
        if t == release_idx:
            s_new[t] = min(s_orig[t], stop_s + resume_step)
        else:
            s_new[t] = min(s_orig[t], s_new[t - 1] + resume_step)

    # Keep progress monotonic and valid.
    s_new = np.maximum.accumulate(s_new)
    s_new = np.clip(s_new, 0.0, float(s_orig[-1]))
    pred = _interp_path(original_xyz, s_orig, s_new)
    return pred, {
        "brake_start": int(brake_start),
        "stop_idx": int(stop_idx),
        "release_idx": int(release_idx),
        "conflict_idx": int(conflict_idx),
        "stop_s_m": float(stop_s),
        "resume_step_m_per_frame": float(resume_step),
    }


def _min_distances(a_xyz: np.ndarray, b_xyz: np.ndarray) -> np.ndarray:
    n = min(len(a_xyz), len(b_xyz))
    if n == 0:
        return np.zeros(0, dtype=float)
    return np.linalg.norm(a_xyz[:n, :2] - b_xyz[:n, :2], axis=1)


def _unique_ints(values: list[int]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for value in values:
        ivalue = int(value)
        if ivalue in seen:
            continue
        seen.add(ivalue)
        out.append(ivalue)
    return out


def _unique_floats(values: list[float]) -> list[float]:
    out: list[float] = []
    seen: set[float] = set()
    for value in values:
        fvalue = round(float(value), 6)
        if fvalue in seen:
            continue
        seen.add(fvalue)
        out.append(float(value))
    return out


def _candidate_is_reasonable(metrics: dict[str, float], args: argparse.Namespace) -> bool:
    progress_loss_m = max(0.0, -float(metrics["progress_delta_final_m"]))
    if float(metrics["predicted_min_distance_m"]) < float(metrics["original_min_distance_m"]) - float(args.max_clearance_drop_m):
        return False
    if progress_loss_m > float(args.max_progress_loss_m):
        return False
    if float(metrics["response_mean_shift_m"]) > float(args.max_mean_shift_m):
        return False
    if float(metrics["response_final_shift_m"]) > float(args.max_final_shift_m):
        return False
    if float(metrics["predicted_max_step_m"]) > float(args.max_step_m):
        return False
    return True


def _candidate_score(metrics: dict[str, float]) -> float:
    progress_loss_m = max(0.0, -float(metrics["progress_delta_final_m"]))
    return (
        2.5 * float(metrics["clearance_gain_m"])
        - 0.05 * progress_loss_m
        - 0.02 * float(metrics["response_mean_shift_m"])
    )


def _select_response_candidate(
    original_xyz: np.ndarray,
    target_xyz: np.ndarray,
    conflict_idx: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any], str]:
    baseline = classify_response_against_original(
        target_xyz=target_xyz,
        original_xyz=original_xyz,
        predicted_xyz=original_xyz,
        risk_distance_m=float(args.influence_distance_m),
        collision_distance_m=min(float(args.influence_distance_m), 3.0),
    )
    best_xyz = original_xyz.copy()
    best_diag: dict[str, Any] = {
        "reason": "keep_original",
        "selected_candidate": None,
        "accepted_candidates": 0,
        "baseline_metrics": baseline["interaction_metrics"],
    }
    best_mode = "intersim_lite_keep"
    best_score = 0.0

    brake_options = _unique_ints([max(2, args.brake_frames // 2), args.brake_frames])
    stop_margin_options = _unique_ints([1, max(1, args.stop_margin_frames // 2), args.stop_margin_frames])
    hold_options = _unique_ints([0, max(1, args.hold_frames // 4), max(1, args.hold_frames // 2)])
    resume_options = _unique_floats([1.0, min(float(args.resume_speedup), 1.1)])

    accepted = 0
    tried = 0
    rejected_examples: list[dict[str, Any]] = []
    for brake_frames in brake_options:
        for stop_margin_frames in stop_margin_options:
            for hold_frames in hold_options:
                for resume_speedup in resume_options:
                    tried += 1
                    candidate_xyz, candidate_diag = _apply_yield_stop_resume(
                        original_xyz,
                        conflict_idx,
                        brake_frames=brake_frames,
                        stop_margin_frames=stop_margin_frames,
                        hold_frames=hold_frames,
                        resume_speedup=resume_speedup,
                    )
                    analysis = classify_response_against_original(
                        target_xyz=target_xyz,
                        original_xyz=original_xyz,
                        predicted_xyz=candidate_xyz,
                        risk_distance_m=float(args.influence_distance_m),
                        collision_distance_m=min(float(args.influence_distance_m), 3.0),
                    )
                    metrics = analysis["interaction_metrics"]
                    if float(metrics["clearance_gain_m"]) < float(args.min_clearance_gain_m):
                        rejected_examples.append(
                            {
                                "candidate": {
                                    "brake_frames": brake_frames,
                                    "stop_margin_frames": stop_margin_frames,
                                    "hold_frames": hold_frames,
                                    "resume_speedup": resume_speedup,
                                },
                                "reason": "insufficient_clearance_gain",
                                "metrics": metrics,
                            }
                        )
                        continue
                    if not _candidate_is_reasonable(metrics, args):
                        rejected_examples.append(
                            {
                                "candidate": {
                                    "brake_frames": brake_frames,
                                    "stop_margin_frames": stop_margin_frames,
                                    "hold_frames": hold_frames,
                                    "resume_speedup": resume_speedup,
                                },
                                "reason": "failed_reasonableness_checks",
                                "metrics": metrics,
                            }
                        )
                        continue
                    accepted += 1
                    score = _candidate_score(metrics)
                    if score <= best_score:
                        continue
                    best_score = score
                    best_xyz = candidate_xyz
                    best_mode = "intersim_lite_yield_stop_resume"
                    best_diag = {
                        **candidate_diag,
                        "selected_candidate": {
                            "brake_frames": brake_frames,
                            "stop_margin_frames": stop_margin_frames,
                            "hold_frames": hold_frames,
                            "resume_speedup": resume_speedup,
                        },
                        "accepted_candidates": accepted,
                        "candidate_score": score,
                        "candidate_metrics": metrics,
                        "baseline_metrics": baseline["interaction_metrics"],
                    }

    if best_mode == "intersim_lite_keep":
        best_diag.update(
            {
                "tried_candidates": tried,
                "accepted_candidates": accepted,
                "rejected_examples": rejected_examples[:3],
            }
        )
    else:
        best_diag["tried_candidates"] = tried
        best_diag["rejected_examples"] = rejected_examples[:3]
    return best_xyz, best_diag, best_mode


def _apply_response(forecast: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    out = copy.deepcopy(forecast)
    target_xyz = _xyz(out["target_agent"]["world_positions_xyz"])
    interaction_risk_distance_m = max(float(args.influence_distance_m), 6.0)
    updated_neighbors = []
    for neighbor in out.get("neighbors", []):
        original_xyz_raw = _xyz(neighbor["original_positions_xyz"])
        original_visible = neighbor.get("original_visible_mask", None)
        original_xyz, invalid_original_indices = fill_invalid_positions_with_previous(
            original_xyz_raw,
            valid_mask=original_visible,
        )
        fallback_yaw = 0.0
        if neighbor.get("predicted_yaw_deg"):
            fallback_yaw = float(neighbor["predicted_yaw_deg"][0])
        elif neighbor.get("history_yaw_deg"):
            fallback_yaw = float(neighbor["history_yaw_deg"][-1])
        distances = _min_distances(original_xyz, target_xyz)
        if len(distances) == 0:
            continue
        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])

        should_yield = min_dist < args.influence_distance_m
        if should_yield:
            predicted_xyz, diag, mode = _select_response_candidate(
                original_xyz,
                target_xyz,
                min_idx,
                args,
            )
        else:
            predicted_xyz = original_xyz.copy()
            diag = {"reason": "outside_influence_distance"}
            mode = "intersim_lite_keep"

        new_distances = _min_distances(predicted_xyz, target_xyz)
        neighbor["original_positions_xyz"] = original_xyz.tolist()
        neighbor["predicted_positions_xyz"] = predicted_xyz.tolist()
        neighbor["predicted_yaw_deg"] = _compute_heading_deg(
            predicted_xyz,
            fallback_yaw_deg=fallback_yaw,
        ).tolist()
        neighbor["response_mode"] = mode
        neighbor["min_distance_m"] = float(new_distances.min()) if len(new_distances) else min_dist
        neighbor["response_diagnostics"] = {
            "adapter": "intersim_lite",
            "original_min_distance_m": min_dist,
            "predicted_min_distance_m": float(new_distances.min()) if len(new_distances) else min_dist,
            "influence_distance_m": args.influence_distance_m,
            "should_yield": bool(should_yield),
            "original_invalid_frame_indices": invalid_original_indices,
            **diag,
        }
        updated_neighbors.append(
            annotate_neighbor_interaction(
                neighbor,
                target_xyz=target_xyz,
                risk_distance_m=interaction_risk_distance_m,
                collision_distance_m=min(float(args.influence_distance_m), 3.0),
            )
        )

    out["neighbors"] = updated_neighbors
    out["interaction_summary"] = summarize_forecast_interactions(
        out,
        risk_distance_m=interaction_risk_distance_m,
        collision_distance_m=min(float(args.influence_distance_m), 3.0),
    )
    out["debug_note"] = (
        "InterSim-lite adapter: conflict-driven yield/stop/resume. "
        "Not official InterSim; use until WOMD tfexample + M2I weights are available."
    )
    return out


def _plot(path: Path, forecast: dict[str, Any], adapted: dict[str, Any]) -> None:
    target = _xyz(adapted["target_agent"]["world_positions_xyz"])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(target[:, 0], target[:, 1], color="tab:red", linewidth=3, label="inserted target")
    ax.scatter(target[0, 0], target[0, 1], color="tab:red", s=80)
    for old_n, new_n in zip(forecast.get("neighbors", []), adapted.get("neighbors", [])):
        orig = _xyz(old_n["original_positions_xyz"])
        pred = _xyz(new_n["predicted_positions_xyz"])
        label = f"id {new_n['instance_id']} {new_n['response_mode'].replace('intersim_lite_', '')}"
        ax.plot(orig[:, 0], orig[:, 1], color="0.65", linestyle="--", linewidth=1.5)
        ax.plot(pred[:, 0], pred[:, 1], linewidth=2.2, label=label)
    ax.set_title("InterSim-lite response forecast")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--preview-png", type=Path, default=None)
    parser.add_argument("--influence-distance-m", type=float, default=8.0)
    parser.add_argument("--brake-frames", type=int, default=8)
    parser.add_argument("--stop-margin-frames", type=int, default=4)
    parser.add_argument("--hold-frames", type=int, default=12)
    parser.add_argument("--resume-speedup", type=float, default=1.35)
    parser.add_argument("--min-clearance-gain-m", type=float, default=0.1)
    parser.add_argument("--max-clearance-drop-m", type=float, default=0.15)
    parser.add_argument("--max-progress-loss-m", type=float, default=8.0)
    parser.add_argument("--max-mean-shift-m", type=float, default=8.0)
    parser.add_argument("--max-final-shift-m", type=float, default=16.0)
    parser.add_argument("--max-step-m", type=float, default=3.5)
    args = parser.parse_args()

    forecast = _load_json(args.forecast_json)
    adapted = _apply_response(forecast, args)
    _write_json(args.output_json, adapted)
    if args.preview_png is not None:
        args.preview_png.parent.mkdir(parents=True, exist_ok=True)
        _plot(args.preview_png, forecast, adapted)
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
