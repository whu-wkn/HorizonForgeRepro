from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from horizonforge_repro.forecasting.counterphys_interactions import (
    classify_response_against_original,
)


WOMD_FPS = 10.0


def _as_xyz(points: Any) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"expected Nx3 points, got {arr.shape}")
    return arr[:, :3]


def _cumdist(points_xy: np.ndarray) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=np.float64)
    if points_xy.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    progress = np.zeros((points_xy.shape[0],), dtype=np.float64)
    if points_xy.shape[0] > 1:
        progress[1:] = np.cumsum(np.linalg.norm(np.diff(points_xy, axis=0), axis=1))
    return progress


def _interp_path(points_xyz: np.ndarray, s_ref: np.ndarray, s_query: np.ndarray) -> np.ndarray:
    if points_xyz.shape[0] == 0:
        return points_xyz.copy()
    if points_xyz.shape[0] == 1 or float(s_ref[-1]) <= 1e-6:
        return np.repeat(points_xyz[:1], len(s_query), axis=0)
    out = np.zeros((len(s_query), 3), dtype=np.float64)
    for dim in range(3):
        out[:, dim] = np.interp(s_query, s_ref, points_xyz[:, dim])
    return out


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _compute_heading_deg(points_xyz: np.ndarray, fallback_yaw_deg: float) -> np.ndarray:
    yaw_deg = np.full((points_xyz.shape[0],), float(fallback_yaw_deg), dtype=np.float64)
    if points_xyz.shape[0] < 2:
        return yaw_deg
    diffs = np.zeros((points_xyz.shape[0], 2), dtype=np.float64)
    diffs[0] = points_xyz[1, :2] - points_xyz[0, :2]
    diffs[1:] = points_xyz[1:, :2] - points_xyz[:-1, :2]
    for i, (dx, dy) in enumerate(diffs):
        if abs(dx) + abs(dy) > 1e-6:
            yaw_deg[i] = float(np.degrees(np.arctan2(dy, dx)))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


def _estimate_speed_mps(points_xyz: np.ndarray, fps: float = WOMD_FPS) -> np.ndarray:
    n = points_xyz.shape[0]
    speed = np.zeros((n,), dtype=np.float64)
    if n > 1:
        step = np.linalg.norm(np.diff(points_xyz[:, :2], axis=0), axis=1)
        speed[1:] = step * float(fps)
        speed[0] = speed[1]
    return speed


def _path_normals(points_xyz: np.ndarray) -> np.ndarray:
    n = points_xyz.shape[0]
    normals = np.zeros((n, 2), dtype=np.float64)
    if n < 2:
        return normals
    diffs = np.zeros((n, 2), dtype=np.float64)
    diffs[0] = points_xyz[1, :2] - points_xyz[0, :2]
    diffs[1:] = points_xyz[1:, :2] - points_xyz[:-1, :2]
    for i in range(n):
        dx, dy = diffs[i]
        norm = float(np.hypot(dx, dy))
        if norm > 1e-6:
            tx, ty = dx / norm, dy / norm
            normals[i] = np.asarray([-ty, tx], dtype=np.float64)
        elif i > 0:
            normals[i] = normals[i - 1]
    return normals


def _apply_lateral_avoid(
    original_xyz: np.ndarray,
    conflict_idx: int,
    *,
    shift_m: float,
    sigma_frames: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = original_xyz.shape[0]
    out = original_xyz.copy()
    if n == 0:
        return out, {"fallback": "empty"}
    normals = _path_normals(original_xyz)
    frame_idx = np.arange(n, dtype=np.float64)
    sigma = max(float(sigma_frames), 1.0)
    weights = np.exp(-0.5 * ((frame_idx - float(conflict_idx)) / sigma) ** 2)
    out[:, :2] = out[:, :2] + normals * (weights[:, None] * float(shift_m))
    return out, {
        "conflict_idx": int(conflict_idx),
        "shift_m": float(shift_m),
        "sigma_frames": float(sigma),
    }


def _apply_yield_stop_resume(
    original_xyz: np.ndarray,
    conflict_idx: int,
    *,
    brake_frames: int,
    stop_margin_frames: int,
    hold_frames: int,
    resume_speedup: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = int(original_xyz.shape[0])
    if n < 2:
        return original_xyz.copy(), {"fallback": "too_few_points"}

    s_orig = _cumdist(original_xyz[:, :2])
    brake_start = max(0, int(conflict_idx) - int(stop_margin_frames) - int(brake_frames))
    stop_idx = max(0, min(n - 1, int(conflict_idx) - int(stop_margin_frames)))
    release_idx = max(stop_idx + 1, min(n - 1, int(conflict_idx) + int(hold_frames)))
    stop_s = float(s_orig[stop_idx])

    s_new = s_orig.copy()
    if stop_idx > brake_start:
        alpha = _smoothstep(np.linspace(0.0, 1.0, stop_idx - brake_start + 1))
        start_s = float(s_orig[brake_start])
        s_new[brake_start : stop_idx + 1] = (1.0 - alpha) * start_s + alpha * stop_s

    s_new[stop_idx:release_idx] = stop_s

    avg_step = float(np.median(np.diff(s_orig))) if n > 1 else 0.0
    avg_step = max(avg_step, 0.01)
    resume_step = avg_step * float(resume_speedup)
    for t in range(release_idx, n):
        if t == release_idx:
            s_new[t] = min(float(s_orig[t]), stop_s + resume_step)
        else:
            s_new[t] = min(float(s_orig[t]), float(s_new[t - 1]) + resume_step)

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


def _candidate_modes(
    original_xyz: np.ndarray,
    conflict_idx: int,
    *,
    history_xyz: np.ndarray | None,
    max_brake_frames: int,
    max_stop_margin_frames: int,
    max_hold_frames: int,
) -> list[tuple[str, np.ndarray, dict[str, Any]]]:
    modes: list[tuple[str, np.ndarray, dict[str, Any]]] = [("logged", original_xyz.copy(), {})]
    if history_xyz is not None and history_xyz.shape[0] >= 2:
        vel = history_xyz[-1, :2] - history_xyz[-2, :2]
        start = history_xyz[-1].copy()
    elif original_xyz.shape[0] >= 2:
        vel = original_xyz[1, :2] - original_xyz[0, :2]
        start = original_xyz[0].copy()
    else:
        vel = np.zeros((2,), dtype=np.float64)
        start = original_xyz[0].copy()
    cv = np.zeros_like(original_xyz)
    cur = start
    for t in range(original_xyz.shape[0]):
        if t == 0:
            cur = start.copy()
        else:
            cur[:2] = cur[:2] + vel
        cv[t] = cur
    modes.append(("cv", cv, {}))

    brake_options = sorted({max(2, int(max_brake_frames) // 2), int(max_brake_frames)})
    stop_margin_options = sorted({1, max(1, int(max_stop_margin_frames) // 2), int(max_stop_margin_frames)})
    hold_options = sorted({0, max(1, int(max_hold_frames) // 4), max(1, int(max_hold_frames) // 2)})
    resume_options = [1.0, 1.1]
    for brake_frames in brake_options:
        for stop_margin_frames in stop_margin_options:
            for hold_frames in hold_options:
                for resume_speedup in resume_options:
                    pred, diag = _apply_yield_stop_resume(
                        original_xyz,
                        conflict_idx,
                        brake_frames=brake_frames,
                        stop_margin_frames=stop_margin_frames,
                        hold_frames=hold_frames,
                        resume_speedup=resume_speedup,
                    )
                    tag = (
                        f"yield_b{brake_frames}_m{stop_margin_frames}_"
                        f"h{hold_frames}_r{str(resume_speedup).replace('.', 'p')}"
                    )
                    modes.append((tag, pred, diag))
    sigma = max(3.0, original_xyz.shape[0] / 6.0)
    for shift_m in (-0.75, -0.5, 0.5, 0.75):
        pred, diag = _apply_lateral_avoid(
            original_xyz,
            conflict_idx=conflict_idx,
            shift_m=shift_m,
            sigma_frames=sigma,
        )
        tag = f"avoid_lat_{'l' if shift_m > 0 else 'r'}_{str(abs(shift_m)).replace('.', 'p')}"
        modes.append((tag, pred, diag))
    return modes


def build_rollout_bank_index(records: Iterable[dict[str, Any]]) -> dict[tuple[str, int, int, str, int], list[dict[str, Any]]]:
    index: dict[tuple[str, int, int, str, int], list[dict[str, Any]]] = {}
    for row in records:
        key = (
            str(row["scenario_id"]),
            int(row["current_step"]),
            int(row["target_object_id"]),
            str(row["intervention_name"]),
            int(row["candidate_object_id"]),
        )
        rollouts = list(row.get("candidate_rollouts", []))
        if not rollouts:
            continue
        index[key] = rollouts
    return index


def load_rollout_bank_jsonl(path: str) -> dict[tuple[str, int, int, str, int], list[dict[str, Any]]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return build_rollout_bank_index(rows)


def score_candidate_future(
    *,
    target_intervention_xyz: np.ndarray,
    neighbor_logged_xyz: np.ndarray,
    candidate_xyz: np.ndarray,
    pseudo_affected: bool,
    source_mode: str,
    risk_distance_m: float,
    collision_distance_m: float,
    max_clearance_drop_m: float,
    unaffected_shift_tolerance_m: float,
) -> dict[str, Any]:
    analysis = classify_response_against_original(
        target_xyz=target_intervention_xyz,
        original_xyz=neighbor_logged_xyz,
        predicted_xyz=candidate_xyz,
        risk_distance_m=float(risk_distance_m),
        collision_distance_m=float(collision_distance_m),
    )
    metrics = analysis["interaction_metrics"]
    progress_loss_m = max(0.0, -float(metrics["progress_delta_final_m"]))
    mean_shift_m = float(metrics["response_mean_shift_m"])
    final_shift_m = float(metrics["response_final_shift_m"])
    clearance_gain_m = float(metrics["clearance_gain_m"])
    predicted_min_distance_m = float(metrics["predicted_min_distance_m"])
    original_min_distance_m = float(metrics["original_min_distance_m"])
    predicted_max_step_m = float(metrics["predicted_max_step_m"])

    valid = True
    reject_reason = ""
    if predicted_min_distance_m < float(collision_distance_m):
        valid = False
        reject_reason = "collision_risk"
    elif predicted_min_distance_m < original_min_distance_m - float(max_clearance_drop_m):
        valid = False
        reject_reason = "too_much_clearance_drop"
    elif (not pseudo_affected) and mean_shift_m > float(unaffected_shift_tolerance_m):
        valid = False
        reject_reason = "unaffected_shift_too_large"

    if pseudo_affected:
        score = (
            3.0 * clearance_gain_m
            - 0.05 * progress_loss_m
            - 0.06 * mean_shift_m
            - 0.04 * final_shift_m
            - 0.02 * predicted_max_step_m
        )
        if source_mode == "logged":
            score -= 0.2
        if source_mode.startswith("yield_"):
            score += 0.15
        if predicted_min_distance_m >= float(risk_distance_m):
            score += 0.5
        if source_mode.startswith("avoid_lat_"):
            score -= 0.15
    else:
        score = (
            1.0 * clearance_gain_m
            - 0.5 * mean_shift_m
            - 0.25 * final_shift_m
            - 0.05 * progress_loss_m
        )
        if source_mode == "logged":
            score += 0.5

    return {
        "source_mode": str(source_mode),
        "valid": bool(valid),
        "reject_reason": str(reject_reason),
        "score": float(score),
        "analysis": analysis,
    }


def select_neighbor_pseudo_gt(
    *,
    target_intervention_xyz: np.ndarray,
    neighbor_history_xyz: np.ndarray | None,
    neighbor_logged_xyz: np.ndarray,
    neighbor_logged_yaw_deg: np.ndarray,
    pseudo_affected: bool,
    conflict_idx: int,
    risk_distance_m: float,
    collision_distance_m: float,
    max_clearance_drop_m: float,
    unaffected_shift_tolerance_m: float,
    max_brake_frames: int,
    max_stop_margin_frames: int,
    max_hold_frames: int,
    rollout_candidates: list[dict[str, Any]] | None = None,
    strict_unaffected_keep: bool = False,
) -> dict[str, Any]:
    best_xyz = neighbor_logged_xyz.copy()
    best_meta = score_candidate_future(
        target_intervention_xyz=target_intervention_xyz,
        neighbor_logged_xyz=neighbor_logged_xyz,
        candidate_xyz=best_xyz,
        pseudo_affected=bool(pseudo_affected),
        source_mode="logged",
        risk_distance_m=float(risk_distance_m),
        collision_distance_m=float(collision_distance_m),
        max_clearance_drop_m=float(max_clearance_drop_m),
        unaffected_shift_tolerance_m=float(unaffected_shift_tolerance_m),
    )
    best_diag: dict[str, Any] = {}
    candidates = []

    if strict_unaffected_keep and (not bool(pseudo_affected)):
        fallback_yaw = float(neighbor_logged_yaw_deg[-1]) if len(neighbor_logged_yaw_deg) else 0.0
        best_yaw_deg = _compute_heading_deg(neighbor_logged_xyz, fallback_yaw_deg=fallback_yaw)
        best_speed_mps = _estimate_speed_mps(neighbor_logged_xyz)
        return {
            "pseudo_gt_future_local_xyz": neighbor_logged_xyz.tolist(),
            "pseudo_gt_future_local_yaw_deg": best_yaw_deg.tolist(),
            "pseudo_gt_future_speed_mps": best_speed_mps.tolist(),
            "pseudo_gt_source": "logged",
            "pseudo_gt_supervision": "weak_logged_unaffected",
            "pseudo_gt_score": float(best_meta["score"]),
            "pseudo_gt_interaction_label": str(best_meta["analysis"]["interaction_label"]),
            "pseudo_gt_interaction_risk_level": str(best_meta["analysis"]["interaction_risk_level"]),
            "pseudo_gt_metrics": best_meta["analysis"]["interaction_metrics"],
            "pseudo_gt_candidate_bank": candidates,
            "pseudo_gt_selected_diag": {"reason": "strict_unaffected_keep"},
        }

    candidate_modes = _candidate_modes(
        neighbor_logged_xyz,
        conflict_idx=conflict_idx,
        history_xyz=neighbor_history_xyz,
        max_brake_frames=max_brake_frames,
        max_stop_margin_frames=max_stop_margin_frames,
        max_hold_frames=max_hold_frames,
    )
    if rollout_candidates:
        for row in rollout_candidates:
            future_xyz = np.asarray(row.get("future_local_xyz", []), dtype=np.float64)
            if future_xyz.shape != neighbor_logged_xyz.shape:
                continue
            candidate_modes.append(
                (
                    str(row.get("source_mode", "rollout_bank")),
                    future_xyz,
                    {"rollout_bank_meta": row.get("meta", {})},
                )
            )

    for source_mode, candidate_xyz, diag in candidate_modes:
        scored = score_candidate_future(
            target_intervention_xyz=target_intervention_xyz,
            neighbor_logged_xyz=neighbor_logged_xyz,
            candidate_xyz=candidate_xyz,
            pseudo_affected=bool(pseudo_affected),
            source_mode=source_mode,
            risk_distance_m=float(risk_distance_m),
            collision_distance_m=float(collision_distance_m),
            max_clearance_drop_m=float(max_clearance_drop_m),
            unaffected_shift_tolerance_m=float(unaffected_shift_tolerance_m),
        )
        candidates.append(
            {
                "source_mode": source_mode,
                "score": float(scored["score"]),
                "valid": bool(scored["valid"]),
                "reject_reason": str(scored["reject_reason"]),
                "interaction_label": str(scored["analysis"]["interaction_label"]),
                "interaction_risk_level": str(scored["analysis"]["interaction_risk_level"]),
                "metrics": scored["analysis"]["interaction_metrics"],
            }
        )
        if scored["valid"] and float(scored["score"]) > float(best_meta["score"]):
            best_xyz = candidate_xyz
            best_meta = scored
            best_diag = diag

    supervision_kind = "weak_logged_unaffected"
    if bool(pseudo_affected):
        supervision_kind = "pseudo_counterfactual"
        if best_meta["source_mode"] == "logged":
            supervision_kind = "weak_logged_fallback"

    fallback_yaw = float(neighbor_logged_yaw_deg[-1]) if len(neighbor_logged_yaw_deg) else 0.0
    best_yaw_deg = _compute_heading_deg(best_xyz, fallback_yaw_deg=fallback_yaw)
    best_speed_mps = _estimate_speed_mps(best_xyz)
    return {
        "pseudo_gt_future_local_xyz": best_xyz.tolist(),
        "pseudo_gt_future_local_yaw_deg": best_yaw_deg.tolist(),
        "pseudo_gt_future_speed_mps": best_speed_mps.tolist(),
        "pseudo_gt_source": str(best_meta["source_mode"]),
        "pseudo_gt_supervision": supervision_kind,
        "pseudo_gt_score": float(best_meta["score"]),
        "pseudo_gt_interaction_label": str(best_meta["analysis"]["interaction_label"]),
        "pseudo_gt_interaction_risk_level": str(best_meta["analysis"]["interaction_risk_level"]),
        "pseudo_gt_metrics": best_meta["analysis"]["interaction_metrics"],
        "pseudo_gt_candidate_bank": candidates,
        "pseudo_gt_selected_diag": best_diag,
    }


def augment_record_with_pseudo_gt(
    record: dict[str, Any],
    *,
    risk_distance_m: float = 10.0,
    collision_distance_m: float = 3.0,
    max_clearance_drop_m: float = 0.5,
    unaffected_shift_tolerance_m: float = 0.75,
    max_brake_frames: int = 10,
    max_stop_margin_frames: int = 5,
    max_hold_frames: int = 4,
    rollout_bank_index: dict[tuple[str, int, int, str, int], list[dict[str, Any]]] | None = None,
    strict_unaffected_keep: bool = False,
) -> dict[str, Any]:
    out = copy.deepcopy(record)
    target_intervention_xyz = _as_xyz(out["intervention"]["dense_target_future_local_xyz"])
    source_counts: dict[str, int] = {}
    supervision_counts: dict[str, int] = {}
    changed_affected = 0

    for candidate in out.get("candidate_agents", []):
        neighbor_history_xyz = _as_xyz(candidate["history_local_xyz"])
        neighbor_logged_xyz = _as_xyz(candidate["future_local_xyz"])
        neighbor_logged_yaw_deg = np.asarray(candidate.get("future_local_yaw_deg", []), dtype=np.float64)
        dists = np.linalg.norm(target_intervention_xyz[:, :2] - neighbor_logged_xyz[:, :2], axis=1)
        conflict_idx = int(np.argmin(dists)) if dists.size else 0
        rollout_candidates = None
        if rollout_bank_index is not None:
            rollout_key = (
                str(out["scenario_id"]),
                int(out["current_step"]),
                int(out["target"]["object_id"]),
                str(out["intervention"]["name"]),
                int(candidate["object_id"]),
            )
            rollout_candidates = rollout_bank_index.get(rollout_key)
        pseudo = select_neighbor_pseudo_gt(
            target_intervention_xyz=target_intervention_xyz,
            neighbor_history_xyz=neighbor_history_xyz,
            neighbor_logged_xyz=neighbor_logged_xyz,
            neighbor_logged_yaw_deg=neighbor_logged_yaw_deg,
            pseudo_affected=bool(candidate.get("pseudo_affected", False)),
            conflict_idx=conflict_idx,
            risk_distance_m=float(risk_distance_m),
            collision_distance_m=float(collision_distance_m),
            max_clearance_drop_m=float(max_clearance_drop_m),
            unaffected_shift_tolerance_m=float(unaffected_shift_tolerance_m),
            max_brake_frames=int(max_brake_frames),
            max_stop_margin_frames=int(max_stop_margin_frames),
            max_hold_frames=int(max_hold_frames),
            rollout_candidates=rollout_candidates,
            strict_unaffected_keep=bool(strict_unaffected_keep),
        )
        candidate.update(pseudo)
        source = str(pseudo["pseudo_gt_source"])
        supervision = str(pseudo["pseudo_gt_supervision"])
        source_counts[source] = source_counts.get(source, 0) + 1
        supervision_counts[supervision] = supervision_counts.get(supervision, 0) + 1
        if bool(candidate.get("pseudo_affected", False)) and source != "logged":
            changed_affected += 1

    out.setdefault("summary", {})
    out["summary"]["pseudo_gt_source_counts"] = source_counts
    out["summary"]["pseudo_gt_supervision_counts"] = supervision_counts
    out["summary"]["pseudo_gt_changed_affected"] = int(changed_affected)
    return out


def build_pseudo_gt_dataset(
    *,
    in_jsonl: str,
    out_jsonl: str,
    risk_distance_m: float = 10.0,
    collision_distance_m: float = 3.0,
    max_clearance_drop_m: float = 0.5,
    unaffected_shift_tolerance_m: float = 0.75,
    max_brake_frames: int = 10,
    max_stop_margin_frames: int = 5,
    max_hold_frames: int = 4,
    max_records: int | None = None,
    rollout_bank_jsonl: str = "",
    strict_unaffected_keep: bool = False,
) -> dict[str, Any]:
    in_path = Path(in_jsonl).resolve()
    out_path = Path(out_jsonl).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    num_records = 0
    total_candidates = 0
    total_affected = 0
    total_changed_affected = 0
    source_counts: dict[str, int] = {}
    supervision_counts: dict[str, int] = {}

    rollout_bank_index = load_rollout_bank_jsonl(rollout_bank_jsonl) if rollout_bank_jsonl else None

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line_idx, line in enumerate(fin):
            if max_records is not None and line_idx >= int(max_records):
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            augmented = augment_record_with_pseudo_gt(
                record,
                risk_distance_m=float(risk_distance_m),
                collision_distance_m=float(collision_distance_m),
                max_clearance_drop_m=float(max_clearance_drop_m),
                unaffected_shift_tolerance_m=float(unaffected_shift_tolerance_m),
                max_brake_frames=int(max_brake_frames),
                max_stop_margin_frames=int(max_stop_margin_frames),
                max_hold_frames=int(max_hold_frames),
                rollout_bank_index=rollout_bank_index,
                strict_unaffected_keep=bool(strict_unaffected_keep),
            )
            fout.write(json.dumps(augmented, ensure_ascii=False) + "\n")
            num_records += 1

            summary = augmented.get("summary", {})
            total_candidates += int(summary.get("num_candidate_agents", 0))
            total_affected += int(summary.get("num_pseudo_affected", 0))
            total_changed_affected += int(summary.get("pseudo_gt_changed_affected", 0))
            for key, value in summary.get("pseudo_gt_source_counts", {}).items():
                source_counts[str(key)] = source_counts.get(str(key), 0) + int(value)
            for key, value in summary.get("pseudo_gt_supervision_counts", {}).items():
                supervision_counts[str(key)] = supervision_counts.get(str(key), 0) + int(value)

    summary = {
        "in_jsonl": str(in_path),
        "out_jsonl": str(out_path),
        "num_records": int(num_records),
        "total_candidates": int(total_candidates),
        "total_pseudo_affected": int(total_affected),
        "total_changed_affected": int(total_changed_affected),
        "changed_affected_ratio": float(total_changed_affected / max(total_affected, 1)),
        "pseudo_gt_source_counts": source_counts,
        "pseudo_gt_supervision_counts": supervision_counts,
        "risk_distance_m": float(risk_distance_m),
        "collision_distance_m": float(collision_distance_m),
        "max_clearance_drop_m": float(max_clearance_drop_m),
        "unaffected_shift_tolerance_m": float(unaffected_shift_tolerance_m),
        "max_brake_frames": int(max_brake_frames),
        "max_stop_margin_frames": int(max_stop_margin_frames),
        "max_hold_frames": int(max_hold_frames),
        "rollout_bank_jsonl": str(Path(rollout_bank_jsonl).resolve()) if rollout_bank_jsonl else "",
        "strict_unaffected_keep": bool(strict_unaffected_keep),
    }
    summary_path = out_path.with_suffix(out_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
