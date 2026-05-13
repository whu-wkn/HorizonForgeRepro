import argparse
import json
import os
from typing import Any

import imageio
import numpy as np

from horizonforge_repro.run.render_omnire_mesh_replacement import (
    _add_drivestudio_to_path,
    _compute_ring_mask,
    _dilate_mask,
    _extract_frame_meta,
    _harmonize_mesh_rgb,
    _load_and_prepare_mesh,
    _load_cfg,
    _make_feather_alpha,
    _make_shadow_alpha,
    _move_frame_to_device,
    _quat_wxyz_to_rotmat,
    _rotation_z,
    _render_mesh_frame,
    _write_debug_images,
)


def _load_multi_replace_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError(f"multi replace json has no items: {path}")
    return payload


def _load_trajectory_edit_json(path: Any) -> list[dict[str, Any]]:
    if path is None:
        return []
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        edits = payload.get("edits", [])
    else:
        edits = payload
    if not isinstance(edits, list):
        raise ValueError(f"trajectory edit json must contain a list of edits: {path}")
    return edits


def _smoothstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _instance_id_from_edit(edit: dict[str, Any]) -> int:
    if "replace_instance_id" in edit:
        return int(edit["replace_instance_id"])
    if "instance_id" in edit:
        return int(edit["instance_id"])
    raise ValueError(f"trajectory edit missing replace_instance_id/instance_id: {edit}")


def _build_trajectory_overrides(
    edits: list[dict[str, Any]],
    frame_metas: list[dict[str, Any]],
    all_instance_trans: np.ndarray,
    all_instance_quats: np.ndarray,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    overrides: dict[int, dict[str, Any]] = {}
    summaries: list[dict[str, Any]] = []
    frame_count = len(frame_metas)
    if not edits:
        return overrides, summaries

    for edit in edits:
        mode = str(edit.get("mode", "camera_space_linear"))
        if mode != "camera_space_linear":
            raise ValueError(
                "Unsupported trajectory edit mode "
                f"{mode!r}; currently supported: camera_space_linear"
            )
        instance_id = _instance_id_from_edit(edit)
        frame_start = max(0, int(edit.get("frame_start", 0)))
        frame_end = int(edit.get("frame_end", frame_count - 1))
        if frame_end == -1:
            frame_end = frame_count - 1
        frame_end = min(frame_count - 1, frame_end)
        if frame_end < frame_start:
            continue

        start_ds_idx = int(frame_metas[frame_start]["frame_idx"])
        start_c2w = frame_metas[frame_start]["camera_to_world"]
        start_world = all_instance_trans[start_ds_idx, instance_id].astype(np.float64)
        if edit.get("start_camera_xyz") is None:
            start_camera = np.linalg.inv(start_c2w) @ np.array(
                [start_world[0], start_world[1], start_world[2], 1.0],
                dtype=np.float64,
            )
            start_camera = start_camera[:3]
        else:
            start_camera = np.asarray(edit["start_camera_xyz"], dtype=np.float64)

        end_camera = np.asarray(
            edit.get(
                "end_camera_xyz",
                [0.0, float(start_camera[1]), max(4.0, float(start_camera[2]) * 0.25)],
            ),
            dtype=np.float64,
        )
        use_smoothstep = bool(edit.get("smoothstep", True))
        positions: dict[int, np.ndarray] = {}
        rotations: dict[int, np.ndarray] = {}
        denom = max(frame_end - frame_start, 1)

        for render_frame_idx in range(frame_start, frame_end + 1):
            t = (render_frame_idx - frame_start) / denom
            if use_smoothstep:
                t = _smoothstep(t)
            camera_xyz = (1.0 - t) * start_camera + t * end_camera
            c2w = frame_metas[render_frame_idx]["camera_to_world"]
            world_xyz = c2w @ np.array(
                [camera_xyz[0], camera_xyz[1], camera_xyz[2], 1.0],
                dtype=np.float64,
            )
            positions[render_frame_idx] = world_xyz[:3].astype(np.float64)

        yaw_mode = str(edit.get("yaw_mode", "motion"))
        if yaw_mode == "motion":
            for render_frame_idx in range(frame_start, frame_end + 1):
                prev_idx = max(frame_start, render_frame_idx - 1)
                next_idx = min(frame_end, render_frame_idx + 1)
                delta = positions[next_idx] - positions[prev_idx]
                if float(np.linalg.norm(delta[:2])) < 1e-6:
                    ds_idx = int(frame_metas[render_frame_idx]["frame_idx"])
                    rotations[render_frame_idx] = _quat_wxyz_to_rotmat(
                        all_instance_quats[ds_idx, instance_id]
                    )
                else:
                    yaw_deg = float(np.rad2deg(np.arctan2(delta[1], delta[0])))
                    rotations[render_frame_idx] = _rotation_z(yaw_deg)
        elif yaw_mode == "original":
            pass
        else:
            raise ValueError(f"Unsupported yaw_mode {yaw_mode!r}")

        overrides[instance_id] = {
            "positions": positions,
            "rotations": rotations,
            "set_visible": bool(edit.get("set_visible", False)),
            "edit": edit,
        }
        summaries.append(
            {
                "replace_instance_id": instance_id,
                "mode": mode,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "start_camera_xyz": start_camera.tolist(),
                "end_camera_xyz": end_camera.tolist(),
                "yaw_mode": yaw_mode,
            }
        )
    return overrides, summaries


def _prepare_specs(
    payload: dict[str, Any],
    all_instance_sizes: np.ndarray,
    default_target_triangles: int,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for item in payload["items"]:
        instance_id = int(item["replace_instance_id"])
        mesh_path = os.path.abspath(item["mesh_path"])
        texture_image_path = item.get("texture_image_path")
        if texture_image_path:
            texture_image_path = os.path.abspath(texture_image_path)
        mesh_pre_rotate_xyz_deg = tuple(
            float(v) for v in item.get("mesh_pre_rotate_xyz_deg", [0.0, 0.0, 0.0])
        )
        target_triangles = int(item.get("target_triangles", default_target_triangles))
        centered_vertices, faces, colors, canonical_extents = _load_and_prepare_mesh(
            mesh_path=mesh_path,
            target_triangles=target_triangles,
            texture_image_path=texture_image_path,
            mesh_pre_rotate_xyz_deg=mesh_pre_rotate_xyz_deg,
        )
        specs.append(
            {
                "replace_instance_id": instance_id,
                "scene_instance_id": item.get("scene_instance_id"),
                "mesh_path": mesh_path,
                "texture_image_path": texture_image_path,
                "mesh_pre_rotate_xyz_deg": list(mesh_pre_rotate_xyz_deg),
                "mesh_yaw_offset_deg": float(item.get("mesh_yaw_offset_deg", 0.0)),
                "mesh_scale_mult": float(item.get("mesh_scale_mult", 1.0)),
                "mesh_scale_mode": str(item.get("mesh_scale_mode", "per_axis")),
                "material_shader": str(item.get("material_shader", "defaultUnlit")),
                "centered_vertices": centered_vertices,
                "faces": faces,
                "colors": colors,
                "canonical_extents": canonical_extents,
                "target_box_size": all_instance_sizes[instance_id].astype(np.float64),
            }
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace multiple OmniRe dynamic vehicles with mesh assets in one render."
    )
    parser.add_argument("--drivestudio_dir", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--cfg", default=None)
    parser.add_argument("--multi_replace_json", required=True)
    parser.add_argument(
        "--trajectory_edit_json",
        default=None,
        help=(
            "Optional JSON list of per-instance trajectory edits. "
            "Currently supports mode=camera_space_linear."
        ),
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--traj_type", default="front_center_interp")
    parser.add_argument("--target_frames", type=int, default=60)
    parser.add_argument("--novel_target_frames", type=int, default=None)
    parser.add_argument("--traj_slice_start", type=int, default=0)
    parser.add_argument("--traj_slice_end", type=int, default=-1)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--original_mp4", default="original.mp4")
    parser.add_argument("--replaced_mp4", default="replaced.mp4")
    parser.add_argument("--compare_mp4", default="compare.mp4")
    parser.add_argument("--mesh_only_mp4", default="mesh_only.mp4")
    parser.add_argument("--target_triangles", type=int, default=20000)
    parser.add_argument("--depth_epsilon", type=float, default=0.5)
    parser.add_argument("--replacement_diff_threshold", type=float, default=8.0)
    parser.add_argument("--replacement_mask_dilate", type=int, default=4)
    parser.add_argument("--contact_band_height", type=int, default=6)
    parser.add_argument("--shadow_dx", type=int, default=10)
    parser.add_argument("--shadow_dy", type=int, default=6)
    parser.add_argument("--shadow_dilate", type=int, default=6)
    parser.add_argument("--shadow_blur", type=int, default=8)
    parser.add_argument("--shadow_strength", type=float, default=0.28)
    parser.add_argument("--edge_feather_radius", type=int, default=3)
    parser.add_argument("--harmonize_ring_inner", type=int, default=2)
    parser.add_argument("--harmonize_ring_outer", type=int, default=16)
    parser.add_argument("--harmonize_strength", type=float, default=1.0)
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra OmegaConf overrides.",
    )
    args = parser.parse_args()

    _add_drivestudio_to_path(args.drivestudio_dir)

    import torch
    from omegaconf import OmegaConf
    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str

    cfg = _load_cfg(args.ckpt, args.cfg)
    if args.opts:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(args.opts))

    os.makedirs(args.out_dir, exist_ok=True)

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

    novel_target_frames = (
        args.novel_target_frames if args.novel_target_frames is not None else args.target_frames
    )
    novel = dataset.get_novel_render_traj(
        traj_types=[args.traj_type], target_frames=novel_target_frames
    )
    full_traj = novel[args.traj_type]
    slice_start = max(0, int(args.traj_slice_start))
    slice_end = int(args.traj_slice_end)
    if slice_end == -1 or slice_end > full_traj.shape[0]:
        slice_end = full_traj.shape[0]
    if slice_end <= slice_start:
        raise ValueError(
            f"Invalid trajectory slice [{slice_start}, {slice_end}) for length {full_traj.shape[0]}"
        )
    traj = full_traj[slice_start:slice_end].to(
        getattr(dataset.pixel_source, "device", torch.device("cpu"))
    )
    render_data = dataset.prepare_novel_view_render_data(traj)
    original_frame_count = int(getattr(dataset.pixel_source, "num_frames", traj.shape[0]))
    scaled_indices_full = np.linspace(0, original_frame_count - 1, novel_target_frames)
    frame_indices = scaled_indices_full[slice_start:slice_end].round().astype(np.int64).tolist()
    for frame_data, ds_idx in zip(render_data, frame_indices):
        image_infos = frame_data["image_infos"]
        image_infos["frame_idx"].fill_(int(ds_idx))
        normed_time = float(trainer.normalized_timestamps[int(ds_idx)].detach().cpu().item())
        image_infos["normed_time"].fill_(normed_time)
    frame_metas = [_extract_frame_meta(frame_data) for frame_data in render_data]

    rigid = trainer.models.get("RigidNodes")
    if rigid is None:
        raise KeyError(
            f"Trainer has no 'RigidNodes' model. Available model keys: {list(trainer.models.keys())}"
        )
    all_instance_sizes = rigid.instances_size.detach().cpu().numpy()
    all_instance_trans = rigid.instances_trans.detach().cpu().numpy()
    all_instance_quats = rigid.instances_quats.detach().cpu().numpy()
    all_instance_visible = rigid.instances_fv.detach().cpu().numpy()
    num_instances = all_instance_visible.shape[1]

    payload = _load_multi_replace_json(args.multi_replace_json)
    specs = _prepare_specs(
        payload=payload,
        all_instance_sizes=all_instance_sizes,
        default_target_triangles=args.target_triangles,
    )
    replace_ids = []
    for spec in specs:
        instance_id = int(spec["replace_instance_id"])
        if not (0 <= instance_id < num_instances):
            raise ValueError(f"replace_instance_id {instance_id} out of range.")
        replace_ids.append(instance_id)

    original_visibility = rigid.instances_fv[:, replace_ids].clone()
    trajectory_edits = _load_trajectory_edit_json(args.trajectory_edit_json)
    trajectory_overrides, trajectory_edit_summary = _build_trajectory_overrides(
        edits=trajectory_edits,
        frame_metas=frame_metas,
        all_instance_trans=all_instance_trans,
        all_instance_quats=all_instance_quats,
    )

    original_path = os.path.join(args.out_dir, args.original_mp4)
    replaced_path = os.path.join(args.out_dir, args.replaced_mp4)
    compare_path = os.path.join(args.out_dir, args.compare_mp4)
    mesh_only_path = os.path.join(args.out_dir, args.mesh_only_mp4)

    original_writer = imageio.get_writer(original_path, mode="I", fps=args.fps)
    replaced_writer = imageio.get_writer(replaced_path, mode="I", fps=args.fps)
    compare_writer = imageio.get_writer(compare_path, mode="I", fps=args.fps)
    mesh_only_writer = imageio.get_writer(mesh_only_path, mode="I", fps=args.fps)

    first_render_debug: dict[str, Any] | None = None

    try:
        with torch.no_grad():
            for frame_idx, (frame_data, meta) in enumerate(zip(render_data, frame_metas)):
                model_inputs = _move_frame_to_device(frame_data, device)
                ds_frame_idx = meta["frame_idx"]

                outputs_original = trainer(
                    image_infos=model_inputs["image_infos"],
                    camera_infos=model_inputs["cam_infos"],
                    novel_view=True,
                )
                original_rgb = np.clip(
                    outputs_original["rgb"].detach().cpu().numpy() * 255.0,
                    0.0,
                    255.0,
                ).astype(np.uint8)

                rigid.instances_fv[:, replace_ids] = False
                outputs_bg = trainer(
                    image_infos=model_inputs["image_infos"],
                    camera_infos=model_inputs["cam_infos"],
                    novel_view=True,
                )
                bg_rgb = np.clip(
                    outputs_bg["rgb"].detach().cpu().numpy() * 255.0,
                    0.0,
                    255.0,
                ).astype(np.uint8)
                bg_depth = np.asarray(outputs_bg["depth"].detach().cpu().numpy()).squeeze()
                rigid.instances_fv[:, replace_ids] = original_visibility

                diff = np.abs(original_rgb.astype(np.int16) - bg_rgb.astype(np.int16)).mean(axis=2)
                replacement_mask = diff > args.replacement_diff_threshold
                replacement_mask = _dilate_mask(replacement_mask, args.replacement_mask_dilate)

                combined_mesh_rgb = np.zeros_like(bg_rgb)
                combined_mesh_depth = np.full(bg_depth.shape, np.inf, dtype=np.float32)
                combined_mesh_mask = np.zeros(bg_rgb.shape[:2], dtype=bool)

                frame_debug_specs = []
                for spec in specs:
                    instance_id = int(spec["replace_instance_id"])
                    trajectory_override = trajectory_overrides.get(instance_id)
                    override_is_visible = bool(
                        trajectory_override and trajectory_override.get("set_visible")
                    )
                    if not bool(all_instance_visible[ds_frame_idx, instance_id]) and not override_is_visible:
                        continue
                    obj_rot = _quat_wxyz_to_rotmat(all_instance_quats[ds_frame_idx, instance_id])
                    obj_translation = all_instance_trans[ds_frame_idx, instance_id].astype(np.float64)
                    if trajectory_override is not None:
                        override_positions = trajectory_override.get("positions", {})
                        override_rotations = trajectory_override.get("rotations", {})
                        if frame_idx in override_positions:
                            obj_translation = override_positions[frame_idx]
                        if frame_idx in override_rotations:
                            obj_rot = override_rotations[frame_idx]
                    obj_to_world = np.eye(4, dtype=np.float64)
                    obj_to_world[:3, :3] = obj_rot
                    obj_to_world[:3, 3] = obj_translation
                    mesh_rgb, mesh_depth = _render_mesh_frame(
                        centered_vertices=spec["centered_vertices"],
                        faces=spec["faces"],
                        colors=spec["colors"],
                        canonical_extents=spec["canonical_extents"],
                        obj_to_world=obj_to_world,
                        target_box_size=spec["target_box_size"],
                        camera_to_world=meta["camera_to_world"],
                        intrinsics=meta["intrinsics"],
                        width=meta["width"],
                        height=meta["height"],
                        yaw_offset_deg=spec["mesh_yaw_offset_deg"],
                        scale_mult=spec["mesh_scale_mult"],
                        scale_mode=spec["mesh_scale_mode"],
                        material_shader=spec["material_shader"],
                    )
                    mesh_mask = np.isfinite(mesh_depth) & (mesh_depth > 0.0)
                    scene_visible_mask = (bg_depth <= 0.0) | (
                        mesh_depth <= bg_depth + args.depth_epsilon
                    )
                    mesh_mask &= scene_visible_mask | replacement_mask
                    update_mask = mesh_mask & (mesh_depth < combined_mesh_depth)
                    combined_mesh_rgb[update_mask] = mesh_rgb[update_mask]
                    combined_mesh_depth[update_mask] = mesh_depth[update_mask]
                    combined_mesh_mask |= mesh_mask
                    if first_render_debug is None:
                        frame_debug_specs.append(
                            {
                                "replace_instance_id": instance_id,
                                "scene_instance_id": spec.get("scene_instance_id"),
                                "mesh_path": spec["mesh_path"],
                                "obj_translation": obj_translation.tolist(),
                                "mesh_pre_rotate_xyz_deg": spec["mesh_pre_rotate_xyz_deg"],
                                "mesh_yaw_offset_deg": spec["mesh_yaw_offset_deg"],
                                "trajectory_edited": bool(
                                    trajectory_override is not None
                                    and frame_idx in trajectory_override.get("positions", {})
                                ),
                            }
                        )

                contact_mask = np.zeros_like(combined_mesh_mask, dtype=bool)
                if combined_mesh_mask.any():
                    from horizonforge_repro.run.render_omnire_mesh_replacement import _estimate_contact_mask

                    contact_mask = _estimate_contact_mask(combined_mesh_mask, args.contact_band_height)
                shadow_alpha = _make_shadow_alpha(
                    contact_mask=contact_mask,
                    shadow_dx=args.shadow_dx,
                    shadow_dy=args.shadow_dy,
                    shadow_dilate=args.shadow_dilate,
                    shadow_blur=args.shadow_blur,
                    shadow_strength=args.shadow_strength,
                )
                feather_alpha = _make_feather_alpha(combined_mesh_mask, args.edge_feather_radius)
                ring_mask = _compute_ring_mask(
                    combined_mesh_mask,
                    inner_radius=args.harmonize_ring_inner,
                    outer_radius=args.harmonize_ring_outer,
                )
                mesh_rgb_harmonized = _harmonize_mesh_rgb(
                    mesh_rgb=combined_mesh_rgb,
                    bg_rgb=bg_rgb,
                    mesh_mask=combined_mesh_mask,
                    ring_mask=ring_mask,
                    harmonize_strength=args.harmonize_strength,
                )
                shadowed_bg = bg_rgb.astype(np.float32) * (1.0 - shadow_alpha[..., None])
                replaced_rgb = (
                    shadowed_bg * (1.0 - feather_alpha[..., None])
                    + mesh_rgb_harmonized.astype(np.float32) * feather_alpha[..., None]
                )
                replaced_rgb = np.clip(replaced_rgb, 0.0, 255.0).astype(np.uint8)
                compare_rgb = np.concatenate([original_rgb, replaced_rgb], axis=1)

                original_writer.append_data(original_rgb)
                replaced_writer.append_data(replaced_rgb)
                compare_writer.append_data(compare_rgb)
                mesh_only_writer.append_data(mesh_rgb_harmonized)

                if frame_idx == 0:
                    _write_debug_images(
                        out_dir=args.out_dir,
                        original_rgb=original_rgb,
                        bg_rgb=bg_rgb,
                        mesh_rgb=mesh_rgb_harmonized,
                        composite_rgb=replaced_rgb,
                        mesh_mask=combined_mesh_mask,
                        replacement_mask=replacement_mask,
                        contact_mask=contact_mask,
                        shadow_alpha=shadow_alpha,
                        feather_alpha=feather_alpha,
                    )
                    first_render_debug = {
                        "frame_idx": int(frame_idx),
                        "dataset_frame_idx": int(ds_frame_idx),
                        "items": frame_debug_specs,
                    }
    finally:
        rigid.instances_fv[:, replace_ids] = original_visibility
        original_writer.close()
        replaced_writer.close()
        compare_writer.close()
        mesh_only_writer.close()

    manifest = {
        "mode": "multi_replace",
        "multi_replace_json": os.path.abspath(args.multi_replace_json),
        "trajectory_edit_json": (
            os.path.abspath(args.trajectory_edit_json)
            if args.trajectory_edit_json is not None
            else None
        ),
        "trajectory_edit_summary": trajectory_edit_summary,
        "item_count": len(specs),
        "items": [
            {
                "replace_instance_id": int(spec["replace_instance_id"]),
                "scene_instance_id": spec.get("scene_instance_id"),
                "mesh_path": spec["mesh_path"],
                "texture_image_path": spec["texture_image_path"],
                "mesh_pre_rotate_xyz_deg": spec["mesh_pre_rotate_xyz_deg"],
                "mesh_yaw_offset_deg": spec["mesh_yaw_offset_deg"],
                "mesh_scale_mult": spec["mesh_scale_mult"],
                "mesh_scale_mode": spec["mesh_scale_mode"],
                "target_box_size": spec["target_box_size"].tolist(),
                "canonical_extents": spec["canonical_extents"].tolist(),
            }
            for spec in specs
        ],
        "traj_type": args.traj_type,
        "target_frames": args.target_frames,
        "novel_target_frames": novel_target_frames,
        "traj_slice_start": slice_start,
        "traj_slice_end": slice_end,
        "fps": args.fps,
        "target_triangles": args.target_triangles,
        "depth_epsilon": args.depth_epsilon,
        "replacement_diff_threshold": args.replacement_diff_threshold,
        "replacement_mask_dilate": args.replacement_mask_dilate,
        "contact_band_height": args.contact_band_height,
        "shadow_dx": args.shadow_dx,
        "shadow_dy": args.shadow_dy,
        "shadow_dilate": args.shadow_dilate,
        "shadow_blur": args.shadow_blur,
        "shadow_strength": args.shadow_strength,
        "edge_feather_radius": args.edge_feather_radius,
        "harmonize_ring_inner": args.harmonize_ring_inner,
        "harmonize_ring_outer": args.harmonize_ring_outer,
        "harmonize_strength": args.harmonize_strength,
        "original_mp4": original_path,
        "replaced_mp4": replaced_path,
        "compare_mp4": compare_path,
        "mesh_only_mp4": mesh_only_path,
        "frame_indices": [meta["frame_idx"] for meta in frame_metas],
        "first_render_debug": first_render_debug,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[ok] saved original video: {original_path}")
    print(f"[ok] saved replaced video: {replaced_path}")
    print(f"[ok] saved compare video: {compare_path}")
    print(f"[ok] saved mesh-only video: {mesh_only_path}")
    print(f"[ok] saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
