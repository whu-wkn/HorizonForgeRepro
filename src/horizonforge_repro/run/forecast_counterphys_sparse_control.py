import argparse
import json
import math
import os
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from horizonforge_repro.forecasting.counterphys_interactions import (
    annotate_neighbor_interaction,
    fill_invalid_positions_with_previous,
    summarize_forecast_interactions,
)
from horizonforge_repro.run.render_omnire_mesh_replacement import (
    _add_drivestudio_to_path,
    _compose_obj_to_world,
    _extract_frame_meta,
    _load_cfg,
    _quat_wxyz_to_rotmat,
    _rotation_z,
    _rotation_to_yaw_deg,
)


def _interpolate_sparse_waypoints(
    sparse_waypoints: list[dict],
    target_frames: int,
) -> np.ndarray:
    if not sparse_waypoints:
        raise ValueError("sparse_waypoints must not be empty.")

    sparse_waypoints = sorted(sparse_waypoints, key=lambda x: int(x["frame"]))
    frames = np.array([int(w["frame"]) for w in sparse_waypoints], dtype=np.int64)
    values = np.array([w["local_offset_xyz"] for w in sparse_waypoints], dtype=np.float64)

    if frames[0] != 0:
        raise ValueError("The first sparse waypoint must start at frame 0.")
    if frames[-1] != target_frames - 1:
        raise ValueError(
            f"The last sparse waypoint must end at frame {target_frames - 1}, got {frames[-1]}."
        )

    dense = np.zeros((target_frames, 3), dtype=np.float64)
    query = np.arange(target_frames, dtype=np.float64)
    for axis in range(3):
        dense[:, axis] = np.interp(query, frames.astype(np.float64), values[:, axis])
    return dense


def _compute_target_world_positions(
    anchor_translations: np.ndarray,
    anchor_quats: np.ndarray,
    local_offsets: np.ndarray,
    world_offset: np.ndarray,
    reference_mode: str = "anchor_start_yaw_only",
) -> np.ndarray:
    positions = []
    if anchor_translations.shape[0] != local_offsets.shape[0] or anchor_quats.shape[0] != local_offsets.shape[0]:
        raise ValueError(
            "anchor sequence length mismatch: "
            f"translations={anchor_translations.shape[0]}, quats={anchor_quats.shape[0]}, offsets={local_offsets.shape[0]}"
        )

    anchor_start_translation = anchor_translations[0]
    anchor_start_rot = _quat_wxyz_to_rotmat(anchor_quats[0])
    anchor_start_yaw_rot = _rotation_z(_rotation_to_yaw_deg(anchor_start_rot))

    for idx, offset in enumerate(local_offsets):
        if reference_mode == "anchor_start_full":
            obj_to_world = _compose_obj_to_world(
                rotation=anchor_start_rot,
                translation=anchor_start_translation,
                local_offset=offset,
                world_offset=world_offset,
            )
            positions.append(obj_to_world[:3, 3].copy())
        elif reference_mode == "anchor_start_yaw_only":
            xy = anchor_start_translation[:2] + (anchor_start_yaw_rot[:2, :2] @ offset[:2]) + world_offset[:2]
            z = anchor_start_translation[2] + offset[2] + world_offset[2]
            positions.append(np.array([xy[0], xy[1], z], dtype=np.float64))
        elif reference_mode == "anchor_per_frame_yaw_only":
            anchor_translation = anchor_translations[idx]
            anchor_rot = _quat_wxyz_to_rotmat(anchor_quats[idx])
            yaw_rot = _rotation_z(_rotation_to_yaw_deg(anchor_rot))
            xy = anchor_translation[:2] + (yaw_rot[:2, :2] @ offset[:2]) + world_offset[:2]
            z = anchor_translation[2] + offset[2] + world_offset[2]
            positions.append(np.array([xy[0], xy[1], z], dtype=np.float64))
        else:
            raise ValueError(f"Unknown target reference mode: {reference_mode}")
    return np.asarray(positions, dtype=np.float64)


def _compute_heading_and_speed(
    positions: np.ndarray,
    fps: int,
    fallback_yaw_deg: float,
    heading_window: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    num_frames = positions.shape[0]
    diffs = np.zeros((num_frames, 2), dtype=np.float64)
    for i in range(num_frames):
        left = max(0, i - heading_window)
        right = min(num_frames - 1, i + heading_window)
        if right == left:
            diffs[i] = 0.0
        else:
            diffs[i] = positions[right, :2] - positions[left, :2]
    speed = np.linalg.norm(np.diff(positions, axis=0, prepend=positions[:1]), axis=1) * fps
    yaw_deg = np.full((positions.shape[0],), fallback_yaw_deg, dtype=np.float64)
    for i in range(positions.shape[0]):
        dx, dy = diffs[i]
        if abs(dx) + abs(dy) > 1e-6:
            yaw_deg[i] = math.degrees(math.atan2(dy, dx))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg, speed


def _smooth_positions(positions: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or positions.shape[0] < 3:
        return positions.copy()
    if window % 2 == 0:
        window += 1
    radius = window // 2
    out = positions.copy()
    for axis in range(positions.shape[1]):
        vals = positions[:, axis]
        padded = np.pad(vals, (radius, radius), mode="edge")
        kernel = np.ones(window, dtype=np.float64) / float(window)
        out[:, axis] = np.convolve(padded, kernel, mode="valid")
    return out


def _simulate_hold_resume(
    original_positions: np.ndarray,
    stop_idx: int,
    release_frame: int,
    resume_speedup: float = 1.0,
) -> np.ndarray:
    predicted = original_positions.copy()
    hold_pos = original_positions[stop_idx].copy()
    release_frame = max(release_frame, stop_idx)

    for i in range(stop_idx, min(release_frame + 1, len(predicted))):
        predicted[i] = hold_pos

    for i in range(release_frame + 1, len(predicted)):
        resume_step = max(0.0, float(i - release_frame))
        source_idx = stop_idx + int(math.floor(resume_speedup * resume_step))
        source_idx = min(source_idx, len(original_positions) - 1)
        predicted[i] = original_positions[source_idx]
    return predicted


def _compute_scale_profile(
    original_positions: np.ndarray,
    predicted_positions: np.ndarray,
) -> np.ndarray:
    orig_step = np.linalg.norm(
        np.diff(original_positions[:, :2], axis=0, prepend=original_positions[:1, :2]),
        axis=1,
    )
    pred_step = np.linalg.norm(
        np.diff(predicted_positions[:, :2], axis=0, prepend=predicted_positions[:1, :2]),
        axis=1,
    )
    scale = np.ones_like(orig_step, dtype=np.float64)
    valid = orig_step > 1e-6
    scale[valid] = pred_step[valid] / orig_step[valid]
    return np.clip(scale, 0.0, 1.5)


def _predict_neighbor_response(
    original_positions: np.ndarray,
    target_positions: np.ndarray,
    fps: int,
    interaction_radius: float,
    max_slowdown: float,
    safe_distance_m: float = 3.0,
    release_distance_m: float = 4.5,
    resume_speedup: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    dists = np.linalg.norm(original_positions[:, :2] - target_positions[:, :2], axis=1)
    min_dist = float(dists.min())
    if min_dist >= interaction_radius:
        return original_positions.copy(), np.ones_like(dists), min_dist, "keep"

    conflict_idx = int(np.argmin(dists))
    conflict_xy = original_positions[conflict_idx, :2]
    target_conflict_dists = np.linalg.norm(target_positions[:, :2] - conflict_xy[None, :], axis=1)

    release_frame = conflict_idx
    for i in range(conflict_idx, len(target_conflict_dists)):
        if target_conflict_dists[i] >= release_distance_m:
            release_frame = i
            break
    else:
        release_frame = len(target_conflict_dists) - 1

    best_predicted = None
    best_scale = None
    best_min_dist = -1.0
    chosen_stop_idx = None
    for stop_idx in range(conflict_idx, -1, -1):
        candidate = _simulate_hold_resume(
            original_positions=original_positions,
            stop_idx=stop_idx,
            release_frame=release_frame,
            resume_speedup=resume_speedup,
        )
        cand_dists = np.linalg.norm(candidate[:, :2] - target_positions[:, :2], axis=1)
        cand_min_dist = float(cand_dists.min())
        best_predicted = candidate
        best_scale = _compute_scale_profile(original_positions, candidate)
        best_min_dist = cand_min_dist
        chosen_stop_idx = stop_idx
        if cand_min_dist >= safe_distance_m:
            break

    response_mode = (
        f"yield_hold_stopidx_{chosen_stop_idx}"
        if chosen_stop_idx is not None and chosen_stop_idx < conflict_idx
        else "yield_hold"
    )
    return best_predicted, best_scale, best_min_dist, response_mode


def _select_neighbors(
    all_positions: np.ndarray,
    all_visible: np.ndarray,
    frame_indices: list[int],
    target_positions: np.ndarray,
    top_k: int,
) -> list[int]:
    first_frame = frame_indices[0]
    visible_ids = np.where(all_visible[first_frame])[0].tolist()
    scored = []
    for ins_id in visible_ids:
        pos = all_positions[frame_indices, ins_id, :]
        d = np.linalg.norm(pos[:, :2] - target_positions[:, :2], axis=1).min()
        scored.append((float(d), int(ins_id)))
    scored.sort(key=lambda x: x[0])
    return [ins_id for _, ins_id in scored[:top_k]]


def _draw_bev_preview(
    out_path: str,
    target_positions: np.ndarray,
    neighbors: list[dict],
) -> None:
    all_pts = [target_positions[:, :2]]
    for n in neighbors:
        all_pts.append(np.asarray(n["original_positions_xyz"], dtype=np.float64)[:, :2])
        all_pts.append(np.asarray(n["predicted_positions_xyz"], dtype=np.float64)[:, :2])
    pts = np.concatenate(all_pts, axis=0)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = np.maximum(maxs - mins, 1e-3)

    width = 900
    height = 900
    pad = 60
    scale = min((width - 2 * pad) / span[0], (height - 2 * pad) / span[1])

    def _map(xy: np.ndarray) -> tuple[float, float]:
        px = pad + (xy[0] - mins[0]) * scale
        py = height - (pad + (xy[1] - mins[1]) * scale)
        return float(px), float(py)

    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    # Target trajectory
    target_xy = [_map(xy) for xy in target_positions[:, :2]]
    draw.line(target_xy, fill=(32, 96, 220), width=6)

    for neighbor in neighbors:
        orig_xy = [_map(np.asarray(xy[:2], dtype=np.float64)) for xy in neighbor["original_positions_xyz"]]
        pred_xy = [_map(np.asarray(xy[:2], dtype=np.float64)) for xy in neighbor["predicted_positions_xyz"]]
        draw.line(orig_xy, fill=(160, 160, 160), width=3)
        draw.line(pred_xy, fill=(220, 64, 64), width=4)

    # Mark starts
    tx, ty = target_xy[0]
    draw.ellipse((tx - 7, ty - 7, tx + 7, ty + 7), fill=(32, 96, 220))
    image.save(out_path)


def _build_rigid_scene_to_model_ids(
    dataset,
    rigid_init_cfg,
) -> list[int]:
    rigid_instance_dict = dataset.get_init_objects(
        cur_node_type="RigidNodes",
        **rigid_init_cfg,
    )
    return [int(scene_instance_id) for scene_instance_id in rigid_instance_dict.keys()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prototype forecast-conditioned trajectory completion for CounterPhys."
    )
    parser.add_argument("--drivestudio_dir", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--cfg", default=None)
    parser.add_argument("--protocol_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--traj_type", default=None)
    parser.add_argument("--target_frames", type=int, default=None)
    parser.add_argument("--novel_target_frames", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--traj_slice_start", type=int, default=0)
    parser.add_argument("--traj_slice_end", type=int, default=-1)
    parser.add_argument("--export_history_frames", type=int, default=20)
    parser.add_argument("--opts", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    with open(args.protocol_json, "r", encoding="utf-8") as f:
        protocol = json.load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    _add_drivestudio_to_path(args.drivestudio_dir)

    import torch
    from omegaconf import OmegaConf
    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str

    cfg = _load_cfg(args.ckpt, args.cfg)
    if args.opts:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(args.opts))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        cfg.data.preload_device = "cpu"

    dataset = DrivingDataset(data_cfg=cfg.data)
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer,
        num_timesteps=getattr(dataset, "num_img_timesteps", None),
        model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),
        num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,
        scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=device,
    )
    trainer.resume_from_checkpoint(ckpt_path=args.ckpt, load_only_model=True)
    trainer.set_eval()

    traj_type = args.traj_type if args.traj_type is not None else protocol.get("traj_type", "front_center_interp")
    target_frames = int(args.target_frames) if args.target_frames is not None else int(protocol.get("target_frames", 60))
    fps = int(args.fps) if args.fps is not None else int(protocol.get("fps", 24))

    novel_target_frames = int(args.novel_target_frames) if args.novel_target_frames is not None else target_frames
    novel = dataset.get_novel_render_traj(traj_types=[traj_type], target_frames=novel_target_frames)
    full_traj = novel[traj_type]
    slice_start = max(0, int(args.traj_slice_start))
    slice_end = int(args.traj_slice_end)
    if slice_end == -1 or slice_end > full_traj.shape[0]:
        slice_end = full_traj.shape[0]
    if slice_end <= slice_start:
        raise ValueError(
            f"Invalid trajectory slice [{slice_start}, {slice_end}) for length {full_traj.shape[0]}"
        )
    traj = full_traj[slice_start:slice_end].to(getattr(dataset.pixel_source, "device", torch.device("cpu")))
    render_data = dataset.prepare_novel_view_render_data(traj)
    frame_metas = [_extract_frame_meta(frame_data) for frame_data in render_data]
    original_frame_count = int(getattr(dataset.pixel_source, "num_frames", traj.shape[0]))
    scaled_indices_full = np.linspace(0, original_frame_count - 1, novel_target_frames)
    frame_indices = scaled_indices_full[slice_start:slice_end].round().astype(np.int64).tolist()
    for meta, ds_idx in zip(frame_metas, frame_indices):
        meta["frame_idx"] = int(ds_idx)

    rigid = trainer.models.get("RigidNodes")
    if rigid is None:
        raise KeyError(
            f"Trainer has no 'RigidNodes' model. Available keys: {list(trainer.models.keys())}"
        )

    all_positions = rigid.instances_trans.detach().cpu().numpy()
    all_quats = rigid.instances_quats.detach().cpu().numpy()
    all_visible = rigid.instances_fv.detach().cpu().numpy()

    anchor_instance_id_raw = int(protocol["anchor_instance_id"])
    rigid_scene_to_model_ids: Optional[list[int]] = None
    anchor_instance_id = anchor_instance_id_raw
    if not (0 <= anchor_instance_id_raw < all_positions.shape[1]):
        rigid_scene_to_model_ids = _build_rigid_scene_to_model_ids(
            dataset=dataset,
            rigid_init_cfg=cfg.model.RigidNodes.init,
        )
        if anchor_instance_id_raw not in rigid_scene_to_model_ids:
            raise IndexError(
                "anchor_instance_id is neither a valid RigidNodes local index nor a "
                f"scene instance id kept by RigidNodes: {anchor_instance_id_raw}"
            )
        anchor_instance_id = rigid_scene_to_model_ids.index(anchor_instance_id_raw)
    top_k = int(protocol.get("neighbor_top_k", 5))
    interaction_radius = float(protocol.get("interaction_radius_m", 8.0))
    max_slowdown = float(protocol.get("max_neighbor_slowdown", 0.65))
    safe_distance_m = float(protocol.get("neighbor_safe_distance_m", 3.0))
    release_distance_m = float(protocol.get("neighbor_release_distance_m", 4.5))
    resume_speedup = float(protocol.get("neighbor_resume_speedup", 1.0))
    target_reference_mode = str(protocol.get("target_reference_mode", "anchor_start_yaw_only"))
    target_smooth_window = int(protocol.get("target_smooth_window", 1))
    target_heading_window = int(protocol.get("target_heading_window", 3))

    first_ds_frame = frame_indices[0]
    anchor_sequence_translations = all_positions[frame_indices, anchor_instance_id].astype(np.float64)
    anchor_sequence_quats = all_quats[frame_indices, anchor_instance_id].astype(np.float64)
    anchor_start_translation = anchor_sequence_translations[0]
    anchor_start_rot = _quat_wxyz_to_rotmat(anchor_sequence_quats[0])
    anchor_start_yaw_deg = _rotation_to_yaw_deg(anchor_start_rot)

    local_offsets = _interpolate_sparse_waypoints(
        sparse_waypoints=protocol["sparse_waypoints"],
        target_frames=target_frames,
    )
    world_offset = np.asarray(protocol.get("insert_world_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    target_positions = _compute_target_world_positions(
        anchor_translations=anchor_sequence_translations,
        anchor_quats=anchor_sequence_quats,
        local_offsets=local_offsets,
        world_offset=world_offset,
        reference_mode=target_reference_mode,
    )
    target_positions = _smooth_positions(target_positions, window=target_smooth_window)
    target_yaw_deg, target_speed_mps = _compute_heading_and_speed(
        positions=target_positions,
        fps=fps,
        fallback_yaw_deg=anchor_start_yaw_deg,
        heading_window=target_heading_window,
    )
    logged_target_positions = anchor_sequence_translations.copy()
    logged_target_yaw_deg, logged_target_speed_mps = _compute_heading_and_speed(
        positions=logged_target_positions,
        fps=fps,
        fallback_yaw_deg=anchor_start_yaw_deg,
        heading_window=target_heading_window,
    )

    neighbor_ids = _select_neighbors(
        all_positions=all_positions,
        all_visible=all_visible,
        frame_indices=frame_indices,
        target_positions=target_positions,
        top_k=top_k,
    )

    first_ds_frame = frame_indices[0]
    history_start = max(0, first_ds_frame - int(args.export_history_frames))
    history_frame_indices = list(range(history_start, first_ds_frame))

    neighbors = []
    for ins_id in neighbor_ids:
        original_positions_raw = all_positions[frame_indices, ins_id, :].astype(np.float64)
        history_positions_raw = all_positions[history_frame_indices, ins_id, :].astype(np.float64)
        original_visible = all_visible[frame_indices, ins_id].astype(bool)
        history_visible = all_visible[history_frame_indices, ins_id].astype(bool)
        original_positions, original_invalid = fill_invalid_positions_with_previous(
            original_positions_raw,
            valid_mask=original_visible,
        )
        history_positions, history_invalid = fill_invalid_positions_with_previous(
            history_positions_raw,
            valid_mask=history_visible,
        )
        predicted_positions, scale_profile, min_dist, response_mode = _predict_neighbor_response(
            original_positions=original_positions,
            target_positions=target_positions,
            fps=fps,
            interaction_radius=interaction_radius,
            max_slowdown=max_slowdown,
            safe_distance_m=safe_distance_m,
            release_distance_m=release_distance_m,
            resume_speedup=resume_speedup,
        )
        predicted_yaw_deg, _ = _compute_heading_and_speed(
            positions=predicted_positions,
            fps=fps,
            fallback_yaw_deg=_rotation_to_yaw_deg(
                _quat_wxyz_to_rotmat(all_quats[first_ds_frame, ins_id])
            ),
        )
        history_yaw_deg = [
            _rotation_to_yaw_deg(_quat_wxyz_to_rotmat(all_quats[hist_frame, ins_id]))
            for hist_frame in history_frame_indices
        ]
        neighbors.append(
            annotate_neighbor_interaction(
                {
                    "instance_id": int(ins_id),
                    "scene_instance_id": (
                        int(rigid_scene_to_model_ids[ins_id])
                        if rigid_scene_to_model_ids is not None
                        else int(ins_id)
                    ),
                    "response_mode": response_mode,
                    "scale_profile": scale_profile.tolist(),
                    "history_frame_indices": history_frame_indices,
                    "history_positions_xyz": history_positions.tolist(),
                    "history_yaw_deg": history_yaw_deg,
                    "original_positions_xyz": original_positions.tolist(),
                    "original_invalid_frame_indices": original_invalid,
                    "history_invalid_frame_indices": history_invalid,
                    "predicted_positions_xyz": predicted_positions.tolist(),
                    "predicted_yaw_deg": predicted_yaw_deg.tolist(),
                },
                target_xyz=target_positions,
                risk_distance_m=interaction_radius,
                collision_distance_m=safe_distance_m,
            )
        )

    forecast = {
        "task_type": "counterphys_insertion_sparse_control",
        "scene_ckpt": os.path.abspath(args.ckpt),
        "protocol_json": os.path.abspath(args.protocol_json),
        "traj_type": traj_type,
        "target_frames": target_frames,
        "novel_target_frames": novel_target_frames,
        "fps": fps,
        "frame_indices": frame_indices,
        "history_frame_indices": history_frame_indices,
        "anchor_instance_id": anchor_instance_id,
        "anchor_scene_instance_id": anchor_instance_id_raw,
        "anchor_start_translation_xyz": anchor_start_translation.tolist(),
        "anchor_start_yaw_deg": anchor_start_yaw_deg,
        "target_reference_mode": target_reference_mode,
        "target_smooth_window": target_smooth_window,
        "target_heading_window": target_heading_window,
        "traj_slice_start": slice_start,
        "traj_slice_end": slice_end,
        "target_agent": {
            "local_offsets_xyz": local_offsets.tolist(),
            "logged_world_positions_xyz": logged_target_positions.tolist(),
            "logged_yaw_deg": logged_target_yaw_deg.tolist(),
            "logged_speed_mps": logged_target_speed_mps.tolist(),
            "world_positions_xyz": target_positions.tolist(),
            "yaw_deg": target_yaw_deg.tolist(),
            "speed_mps": target_speed_mps.tolist(),
        },
        "neighbors": neighbors,
    }
    forecast["interaction_summary"] = summarize_forecast_interactions(
        forecast,
        risk_distance_m=interaction_radius,
        collision_distance_m=safe_distance_m,
    )

    forecast_json = os.path.join(args.out_dir, "forecast.json")
    with open(forecast_json, "w", encoding="utf-8") as f:
        json.dump(forecast, f, indent=2)

    preview_png = os.path.join(args.out_dir, "trajectory_preview.png")
    _draw_bev_preview(
        out_path=preview_png,
        target_positions=target_positions,
        neighbors=neighbors,
    )

    summary = {
        "neighbor_ids": neighbor_ids,
        "num_neighbors": len(neighbors),
        "interaction_radius_m": interaction_radius,
        "max_neighbor_slowdown": max_slowdown,
        "neighbor_safe_distance_m": safe_distance_m,
        "neighbor_release_distance_m": release_distance_m,
        "neighbor_resume_speedup": resume_speedup,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[ok] wrote {forecast_json}")
    print(f"[ok] wrote {preview_png}")


if __name__ == "__main__":
    main()
