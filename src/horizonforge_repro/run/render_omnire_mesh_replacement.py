from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

import imageio
import numpy as np
from PIL import Image


def _add_drivestudio_to_path(drivestudio_dir: str) -> None:
    sys.path.insert(0, os.path.abspath(drivestudio_dir))


def _load_cfg(ckpt_path: str, cfg_path: Optional[str]) -> "object":
    from omegaconf import OmegaConf

    if cfg_path is not None:
        return OmegaConf.load(cfg_path)

    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    default_cfg = os.path.join(ckpt_dir, "config.yaml")
    if not os.path.exists(default_cfg):
        raise FileNotFoundError(
            f"Config not found. Provide --cfg, or ensure {default_cfg} exists."
        )
    return OmegaConf.load(default_cfg)


def _move_frame_to_device(frame_data: dict, device: "torch.device") -> dict:
    import torch

    moved = {"cam_infos": {}, "image_infos": {}}
    for group_key in ("cam_infos", "image_infos"):
        for key, value in frame_data[group_key].items():
            if isinstance(value, torch.Tensor):
                moved[group_key][key] = value.to(device, non_blocking=True)
            else:
                moved[group_key][key] = value
    return moved


def _extract_frame_meta(frame_data: dict) -> dict:
    cam_infos = frame_data["cam_infos"]
    image_infos = frame_data["image_infos"]
    return {
        "cam_id": int(cam_infos["cam_id"].reshape(-1)[0].item()) if "cam_id" in cam_infos else None,
        "camera_to_world": cam_infos["camera_to_world"].detach().cpu().numpy(),
        "intrinsics": cam_infos["intrinsics"].detach().cpu().numpy(),
        "height": int(cam_infos["height"].reshape(-1)[0].item()),
        "width": int(cam_infos["width"].reshape(-1)[0].item()),
        "frame_idx": int(image_infos["frame_idx"].reshape(-1)[0].item()),
    }


def _build_dataset_camera_render_data(
    dataset: "object",
    camera_id: int,
    frame_indices: list[int],
) -> list[dict]:
    camera_data = getattr(dataset.pixel_source, "camera_data", {})
    if camera_id not in camera_data:
        available = sorted(camera_data.keys())
        raise ValueError(
            f"dataset_camera_id {camera_id} is unavailable in current dataset cameras {available}."
        )
    render_data = []
    camera = camera_data[camera_id]
    for frame_idx in frame_indices:
        image_infos, cam_infos = camera.get_image(int(frame_idx))
        render_data.append({"cam_infos": cam_infos, "image_infos": image_infos})
    return render_data


def _build_waymo_external_camera_render_data(
    dataset: "object",
    camera_id: int,
    frame_indices: list[int],
    reference_camera_id: int,
    downscale_when_loading: float,
) -> list[dict]:
    from datasets.base.pixel_source import get_rays
    from datasets.dataset_meta import DATASETS_CONFIG
    from datasets.waymo.waymo_sourceloader import OPENCV2DATASET
    import torch

    reference_camera = getattr(dataset.pixel_source, "camera_data", {}).get(reference_camera_id)
    if reference_camera is None:
        available = sorted(getattr(dataset.pixel_source, "camera_data", {}).keys())
        raise ValueError(
            f"reference camera {reference_camera_id} is unavailable in loaded dataset cameras {available}."
        )

    dataset_name = getattr(dataset, "type", None)
    if dataset_name != "waymo":
        raise ValueError("external camera fallback currently only supports Waymo scenes.")
    if camera_id not in DATASETS_CONFIG[dataset_name]:
        raise ValueError(f"Waymo camera id {camera_id} is unsupported.")

    data_path = dataset.data_path
    device = getattr(dataset.pixel_source, "device", torch.device("cpu"))
    original_h, original_w = DATASETS_CONFIG[dataset_name][camera_id]["original_size"]
    load_h = int(original_h / downscale_when_loading)
    load_w = int(original_w / downscale_when_loading)

    intrinsic_raw = np.loadtxt(os.path.join(data_path, "intrinsics", f"{camera_id}.txt"))
    fx, fy, cx, cy = intrinsic_raw[0], intrinsic_raw[1], intrinsic_raw[2], intrinsic_raw[3]
    fx = fx * load_w / original_w
    fy = fy * load_h / original_h
    cx = cx * load_w / original_w
    cy = cy * load_h / original_h
    intrinsics = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    cam_to_ego = np.loadtxt(os.path.join(data_path, "extrinsics", f"{camera_id}.txt")) @ OPENCV2DATASET
    ego_to_world_start = np.loadtxt(
        os.path.join(data_path, "ego_pose", f"{int(dataset.start_timestep):03d}.txt")
    )
    ref_unique_img_idx = reference_camera.unique_img_idx.to(device)
    normed_times = dataset.pixel_source.normalized_time.to(device)

    x, y = torch.meshgrid(
        torch.arange(load_w, device=device),
        torch.arange(load_h, device=device),
        indexing="xy",
    )
    pixel_coords = torch.stack([y.float() / load_h, x.float() / load_w], dim=-1)

    render_data = []
    for frame_idx in frame_indices:
        ego_to_world_current = np.loadtxt(os.path.join(data_path, "ego_pose", f"{int(frame_idx):03d}.txt"))
        ego_to_world = np.linalg.inv(ego_to_world_start) @ ego_to_world_current
        camera_to_world = torch.tensor(
            ego_to_world @ cam_to_ego, dtype=torch.float32, device=device
        )
        origins, viewdirs, direction_norm = get_rays(
            x.flatten(), y.flatten(), camera_to_world, intrinsics
        )
        origins = origins.reshape(load_h, load_w, 3)
        viewdirs = viewdirs.reshape(load_h, load_w, 3)
        direction_norm = direction_norm.reshape(load_h, load_w, 1)
        image_infos = {
            "origins": origins,
            "viewdirs": viewdirs,
            "direction_norm": direction_norm,
            "pixel_coords": pixel_coords,
            "normed_time": torch.full(
                (load_h, load_w),
                float(normed_times[int(frame_idx)].item()),
                dtype=torch.float32,
                device=device,
            ),
            "img_idx": torch.full(
                (load_h, load_w),
                int(ref_unique_img_idx[int(frame_idx)].item()),
                dtype=torch.long,
                device=device,
            ),
            "frame_idx": torch.full(
                (load_h, load_w),
                int(frame_idx),
                dtype=torch.long,
                device=device,
            ),
        }
        cam_infos = {
            "cam_id": torch.full(
                (load_h, load_w), int(camera_id), dtype=torch.long, device=device
            ),
            "cam_name": DATASETS_CONFIG[dataset_name][camera_id]["camera_name"],
            "camera_to_world": camera_to_world,
            "height": torch.tensor(load_h, dtype=torch.long, device=device),
            "width": torch.tensor(load_w, dtype=torch.long, device=device),
            "intrinsics": intrinsics,
        }
        render_data.append({"cam_infos": cam_infos, "image_infos": image_infos})
    return render_data


def _load_and_prepare_mesh(
    mesh_path: str,
    target_triangles: int,
    texture_image_path: Optional[str] = None,
    mesh_pre_rotate_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import open3d as o3d
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh")
    pre_rotate = _rotation_xyz(*mesh_pre_rotate_xyz_deg)
    if not np.allclose(pre_rotate, np.eye(3), atol=1e-8):
        rotated_vertices = np.asarray(mesh.vertices) @ pre_rotate.T
        mesh.vertices = rotated_vertices
    colors = _extract_mesh_vertex_colors(mesh)
    if texture_image_path:
        projected_colors = _project_image_to_vertex_colors(
            vertices=np.asarray(mesh.vertices),
            fallback_colors=colors,
            texture_image_path=texture_image_path,
        )
        if projected_colors is not None:
            colors = projected_colors

    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices.copy())
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces.copy())
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    o3d_mesh.compute_vertex_normals()
    if target_triangles > 0 and len(mesh.faces) > target_triangles:
        o3d_mesh = o3d_mesh.simplify_quadric_decimation(
            target_number_of_triangles=target_triangles
        )
        o3d_mesh.compute_vertex_normals()

    vertices = np.asarray(o3d_mesh.vertices).copy()
    faces = np.asarray(o3d_mesh.triangles).copy()
    colors = np.asarray(o3d_mesh.vertex_colors).copy()
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    centered_vertices = vertices - center
    extents = centered_vertices.max(axis=0) - centered_vertices.min(axis=0)
    return centered_vertices, faces, colors, extents


def _extract_mesh_vertex_colors(mesh: "object") -> np.ndarray:
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return np.full((len(mesh.vertices), 3), 0.7, dtype=np.float64)

    if hasattr(visual, "vertex_colors") and visual.vertex_colors is not None:
        vertex_colors = np.asarray(visual.vertex_colors)
        if len(vertex_colors) == len(mesh.vertices):
            return vertex_colors[:, :3].astype(np.float64) / 255.0

    if hasattr(visual, "uv") and visual.uv is not None:
        material = getattr(visual, "material", None)
        image = None
        if material is not None:
            image = getattr(material, "baseColorTexture", None)
            if image is None:
                image = getattr(material, "image", None)
        if image is not None:
            image_np = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)[..., :3]
            height, width = image_np.shape[:2]
            uv = np.asarray(visual.uv, dtype=np.float64)
            u = np.mod(uv[:, 0], 1.0)
            v = 1.0 - np.mod(uv[:, 1], 1.0)
            x = np.clip(np.round(u * (width - 1)).astype(np.int64), 0, width - 1)
            y = np.clip(np.round(v * (height - 1)).astype(np.int64), 0, height - 1)
            return image_np[y, x].astype(np.float64) / 255.0

    return np.full((len(mesh.vertices), 3), 0.7, dtype=np.float64)


def _project_image_to_vertex_colors(
    vertices: np.ndarray,
    fallback_colors: np.ndarray,
    texture_image_path: str,
) -> Optional[np.ndarray]:
    if not os.path.exists(texture_image_path):
        return None

    image_rgba = np.asarray(Image.open(texture_image_path).convert("RGBA"))
    rgb = image_rgba[..., :3].astype(np.float64) / 255.0
    alpha = image_rgba[..., 3].astype(np.float64) / 255.0
    if alpha.max() <= 0.0:
        return None

    extents = vertices.max(axis=0) - vertices.min(axis=0)
    if not np.all(np.isfinite(extents)) or np.any(extents <= 1e-8):
        return None

    # Project the crop onto the mesh side view: longest axis is image width,
    # shortest axis is image height, and thickness is ignored.
    width_axis = int(np.argmax(extents))
    height_axis = int(np.argmin(extents))

    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    u = (vertices[:, width_axis] - mins[width_axis]) / max(maxs[width_axis] - mins[width_axis], 1e-8)
    v = 1.0 - (vertices[:, height_axis] - mins[height_axis]) / max(maxs[height_axis] - mins[height_axis], 1e-8)
    x = np.clip(np.round(u * (rgb.shape[1] - 1)).astype(np.int64), 0, rgb.shape[1] - 1)
    y = np.clip(np.round(v * (rgb.shape[0] - 1)).astype(np.int64), 0, rgb.shape[0] - 1)

    sampled_rgb = rgb[y, x]
    sampled_alpha = alpha[y, x]
    colors = fallback_colors.copy()
    valid = sampled_alpha > 0.1
    colors[valid] = sampled_rgb[valid]
    return colors


def _rotation_x(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c = np.cos(rad)
    s = np.sin(rad)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float64,
    )


def _rotation_y(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c = np.cos(rad)
    s = np.sin(rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _rotation_z(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c = np.cos(rad)
    s = np.sin(rad)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _rotation_xyz(x_deg: float, y_deg: float, z_deg: float) -> np.ndarray:
    return _rotation_z(z_deg) @ _rotation_y(y_deg) @ _rotation_x(x_deg)


def _quat_wxyz_to_rotmat(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.astype(np.float64)
    n = np.linalg.norm([w, x, y, z])
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _compose_obj_to_world(
    rotation: np.ndarray,
    translation: np.ndarray,
    local_offset: np.ndarray,
    world_offset: np.ndarray,
) -> np.ndarray:
    obj_to_world = np.eye(4, dtype=np.float64)
    obj_to_world[:3, :3] = rotation
    obj_to_world[:3, 3] = translation + rotation @ local_offset + world_offset
    return obj_to_world


def _rotation_to_yaw_deg(rotation: np.ndarray) -> float:
    return float(np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])))


def _yaw_deg_to_quat_wxyz(yaw_deg: float) -> np.ndarray:
    rad = np.deg2rad(yaw_deg) * 0.5
    return np.array([np.cos(rad), 0.0, 0.0, np.sin(rad)], dtype=np.float64)


def _load_forecast_json(
    forecast_json: str,
    expected_frame_indices: list[int],
) -> dict:
    with open(forecast_json, "r", encoding="utf-8") as f:
        forecast = json.load(f)

    forecast_frame_indices = [int(x) for x in forecast["frame_indices"]]
    if forecast_frame_indices != [int(x) for x in expected_frame_indices]:
        raise ValueError(
            "forecast frame_indices do not match current render frames: "
            f"{forecast_frame_indices[:5]}... vs {expected_frame_indices[:5]}..."
        )
    return forecast


def _peek_forecast_frame_indices(forecast_json: str) -> list[int]:
    with open(forecast_json, "r", encoding="utf-8") as f:
        forecast = json.load(f)
    return [int(x) for x in forecast["frame_indices"]]


def _render_mesh_frame(
    centered_vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    canonical_extents: np.ndarray,
    obj_to_world: np.ndarray,
    target_box_size: np.ndarray,
    camera_to_world: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    yaw_offset_deg: float,
    scale_mult: float,
    scale_mode: str,
    material_shader: str,
) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    os.environ.setdefault("EGL_PLATFORM", "surfaceless")

    scale = _compute_mesh_scale(
        canonical_extents=canonical_extents,
        target_box_size=target_box_size,
        scale_mult=scale_mult,
        scale_mode=scale_mode,
    )
    local_vertices = centered_vertices * scale
    if yaw_offset_deg != 0.0:
        local_vertices = local_vertices @ _rotation_z(yaw_offset_deg).T

    world_vertices = local_vertices @ obj_to_world[:3, :3].T + obj_to_world[:3, 3]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(world_vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    mesh.compute_vertex_normals()

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0.0, 0.0, 0.0, 0.0])
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = material_shader
    material.base_color = [1.0, 1.0, 1.0, 1.0]
    renderer.scene.add_geometry("mesh", mesh, material)

    world_to_camera = np.linalg.inv(camera_to_world)
    renderer.setup_camera(intrinsics.astype(np.float64), world_to_camera.astype(np.float64), width, height)

    color = np.asarray(renderer.render_to_image())
    depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
    return color, depth


def _compute_mesh_scale(
    canonical_extents: np.ndarray,
    target_box_size: np.ndarray,
    scale_mult: float,
    scale_mode: str,
) -> np.ndarray:
    denom = np.maximum(canonical_extents, 1e-6)
    if scale_mode == "per_axis":
        return (target_box_size / denom) * scale_mult

    if scale_mode == "fit":
        uniform = float(np.min(target_box_size / denom)) * scale_mult
        return np.full(3, uniform, dtype=np.float64)

    axis_map = {"length": 0, "width": 1, "height": 2, "max": int(np.argmax(target_box_size))}
    if scale_mode not in axis_map:
        raise ValueError(f"Unsupported scale_mode: {scale_mode}")

    axis = axis_map[scale_mode]
    uniform = float(target_box_size[axis] / denom[axis]) * scale_mult
    return np.full(3, uniform, dtype=np.float64)


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    dilated = mask.astype(bool)
    for _ in range(radius):
        padded = np.pad(dilated, 1, mode="constant", constant_values=False)
        dilated = (
            padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 1:-1]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )
    return dilated


def _shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    shifted = np.zeros_like(mask, dtype=bool)
    src_y0 = max(0, -dy)
    src_y1 = mask.shape[0] - max(0, dy)
    src_x0 = max(0, -dx)
    src_x1 = mask.shape[1] - max(0, dx)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return shifted


def _box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image.astype(np.float32)
    image_f = image.astype(np.float32)
    acc = np.zeros_like(image_f)
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            acc += _shift_float(image_f, dx, dy)
            count += 1
    return acc / max(count, 1)


def _shift_float(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    shifted = np.zeros_like(image, dtype=np.float32)
    src_y0 = max(0, -dy)
    src_y1 = image.shape[0] - max(0, dy)
    src_x0 = max(0, -dx)
    src_x1 = image.shape[1] - max(0, dx)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)
    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return shifted


def _estimate_contact_mask(mesh_mask: np.ndarray, band_height: int) -> np.ndarray:
    contact_mask = np.zeros_like(mesh_mask, dtype=bool)
    ys, xs = np.where(mesh_mask)
    if len(xs) == 0:
        return contact_mask
    x_min = int(xs.min())
    x_max = int(xs.max())
    for x in range(x_min, x_max + 1):
        col_ys = ys[xs == x]
        if len(col_ys) == 0:
            continue
        y_bottom = int(col_ys.max())
        y_top = max(0, y_bottom - band_height + 1)
        contact_mask[y_top : y_bottom + 1, x] = True
    return contact_mask


def _make_shadow_alpha(
    contact_mask: np.ndarray,
    shadow_dx: int,
    shadow_dy: int,
    shadow_dilate: int,
    shadow_blur: int,
    shadow_strength: float,
) -> np.ndarray:
    shadow_mask = _dilate_mask(contact_mask, shadow_dilate)
    shadow_mask = _shift_mask(shadow_mask, shadow_dx, shadow_dy)
    shadow_alpha = _box_blur(shadow_mask.astype(np.float32), shadow_blur)
    shadow_alpha = np.clip(shadow_alpha * shadow_strength, 0.0, 1.0)
    return shadow_alpha


def _make_feather_alpha(mesh_mask: np.ndarray, feather_radius: int) -> np.ndarray:
    if feather_radius <= 0:
        return mesh_mask.astype(np.float32)
    alpha = _box_blur(mesh_mask.astype(np.float32), feather_radius)
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha[mesh_mask] = np.maximum(alpha[mesh_mask], 0.85)
    return alpha


def _compute_ring_mask(mask: np.ndarray, inner_radius: int, outer_radius: int) -> np.ndarray:
    outer = _dilate_mask(mask, outer_radius)
    inner = _dilate_mask(mask, inner_radius)
    return outer & (~inner)


def _harmonize_mesh_rgb(
    mesh_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    mesh_mask: np.ndarray,
    ring_mask: np.ndarray,
    harmonize_strength: float,
) -> np.ndarray:
    if not mesh_mask.any() or not ring_mask.any():
        return mesh_rgb
    mesh_mean = mesh_rgb[mesh_mask].astype(np.float32).mean(axis=0)
    ring_mean = bg_rgb[ring_mask].astype(np.float32).mean(axis=0)
    if np.any(mesh_mean <= 1e-4):
        return mesh_rgb
    gain = np.clip(ring_mean / np.maximum(mesh_mean, 1.0), 0.65, 1.25)
    gain = (1.0 - harmonize_strength) + harmonize_strength * gain
    out = mesh_rgb.astype(np.float32) * gain.reshape(1, 1, 3)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _write_debug_images(
    out_dir: str,
    original_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    mesh_rgb: np.ndarray,
    composite_rgb: np.ndarray,
    mesh_mask: np.ndarray,
    replacement_mask: np.ndarray,
    contact_mask: np.ndarray,
    shadow_alpha: np.ndarray,
    feather_alpha: np.ndarray,
) -> None:
    debug_dir = os.path.join(out_dir, "debug_frames")
    os.makedirs(debug_dir, exist_ok=True)
    Image.fromarray(original_rgb).save(os.path.join(debug_dir, "original_000.png"))
    Image.fromarray(bg_rgb).save(os.path.join(debug_dir, "background_000.png"))
    Image.fromarray(mesh_rgb).save(os.path.join(debug_dir, "mesh_000.png"))
    Image.fromarray(composite_rgb).save(os.path.join(debug_dir, "composite_000.png"))
    Image.fromarray((mesh_mask.astype(np.uint8) * 255)).save(os.path.join(debug_dir, "mesh_mask_000.png"))
    Image.fromarray((replacement_mask.astype(np.uint8) * 255)).save(
        os.path.join(debug_dir, "replacement_mask_000.png")
    )
    Image.fromarray((contact_mask.astype(np.uint8) * 255)).save(
        os.path.join(debug_dir, "contact_mask_000.png")
    )
    Image.fromarray(np.clip(shadow_alpha * 255.0, 0.0, 255.0).astype(np.uint8)).save(
        os.path.join(debug_dir, "shadow_alpha_000.png")
    )
    Image.fromarray(np.clip(feather_alpha * 255.0, 0.0, 255.0).astype(np.uint8)).save(
        os.path.join(debug_dir, "feather_alpha_000.png")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a harvested mesh into an OmniRe scene for vehicle replacement, insertion, or removal."
    )
    parser.add_argument("--drivestudio_dir", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--cfg", default=None)
    parser.add_argument("--mesh_path", default=None)
    parser.add_argument(
        "--mode",
        choices=["replace", "insert", "remove"],
        default="replace",
        help="replace hides an existing rigid instance first; insert keeps the original scene intact; remove erases an existing rigid instance without inserting a mesh.",
    )
    parser.add_argument(
        "--replace_instance_id",
        type=int,
        default=None,
        help="RigidNodes model instance index for replacement mode.",
    )
    parser.add_argument(
        "--anchor_instance_id",
        type=int,
        default=None,
        help="RigidNodes model instance index whose trajectory is reused for insertion mode.",
    )
    parser.add_argument(
        "--insert_local_offset",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help="Local-frame XYZ offset applied to the anchor trajectory in insertion mode.",
    )
    parser.add_argument(
        "--insert_world_offset",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("WX", "WY", "WZ"),
        help="World-frame XYZ offset applied after the local offset in insertion mode.",
    )
    parser.add_argument(
        "--insert_box_size",
        type=float,
        nargs=3,
        default=None,
        metavar=("L", "W", "H"),
        help="Optional explicit box size for insertion mode; defaults to the anchor instance size.",
    )
    parser.add_argument(
        "--respect_anchor_visibility",
        action="store_true",
        help="If set, insertion only renders on frames where the anchor instance is marked visible.",
    )
    parser.add_argument(
        "--trajectory_mode",
        choices=["anchor", "synthetic_linear"],
        default="anchor",
        help="anchor reuses the anchor instance trajectory; synthetic_linear starts from the first anchor pose and integrates a custom velocity.",
    )
    parser.add_argument(
        "--synthetic_rotation_mode",
        choices=["fixed_anchor_start", "anchor_per_frame", "fixed_yaw"],
        default="fixed_anchor_start",
        help="Rotation policy for synthetic_linear insertion trajectories.",
    )
    parser.add_argument(
        "--synthetic_world_velocity",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("VX", "VY", "VZ"),
        help="World-frame velocity in meters/second for synthetic_linear trajectories.",
    )
    parser.add_argument(
        "--synthetic_local_velocity",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("LVX", "LVY", "LVZ"),
        help="Local-frame velocity in meters/second for synthetic_linear trajectories.",
    )
    parser.add_argument(
        "--synthetic_fixed_yaw_deg",
        type=float,
        default=0.0,
        help="Yaw used when synthetic_rotation_mode=fixed_yaw.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--forecast_json",
        default=None,
        help="Optional CounterPhys forecast.json. If provided, the inserted mesh follows the forecast target trajectory and the scene neighbors can be rendered using predicted positions.",
    )
    parser.add_argument(
        "--disable_forecast_neighbors",
        action="store_true",
        help="If set, ignores neighbor forecasts and only uses the target-agent forecast for the inserted mesh.",
    )
    parser.add_argument("--traj_type", default="front_center_interp")
    parser.add_argument(
        "--dataset_camera_id",
        type=int,
        default=None,
        help="If set, render original dataset camera frames for this camera id instead of a novel-view trajectory.",
    )
    parser.add_argument(
        "--dataset_camera_img_idx_ref_camera_id",
        type=int,
        default=0,
        help="When dataset_camera_id is not part of the loaded training cameras, borrow img_idx from this loaded camera id.",
    )
    parser.add_argument(
        "--dataset_camera_downscale_when_loading",
        type=float,
        default=None,
        help="Optional load-time downscale for external dataset_camera_id fallback. Defaults to the first configured camera downscale.",
    )
    parser.add_argument("--target_frames", type=int, default=12)
    parser.add_argument("--novel_target_frames", type=int, default=None)
    parser.add_argument("--traj_slice_start", type=int, default=0)
    parser.add_argument("--traj_slice_end", type=int, default=-1)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--original_mp4", default="original.mp4")
    parser.add_argument("--replaced_mp4", default="replaced.mp4")
    parser.add_argument("--compare_mp4", default="compare.mp4")
    parser.add_argument("--mesh_only_mp4", default="mesh_only.mp4")
    parser.add_argument("--background_mp4", default="edited_background.mp4")
    parser.add_argument("--target_triangles", type=int, default=20000)
    parser.add_argument(
        "--mesh_pre_rotate_xyz_deg",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("RX", "RY", "RZ"),
        help="Local XYZ Euler rotation applied before measuring mesh extents and scaling.",
    )
    parser.add_argument("--mesh_yaw_offset_deg", type=float, default=0.0)
    parser.add_argument("--mesh_scale_mult", type=float, default=1.0)
    parser.add_argument(
        "--mesh_scale_mode",
        choices=["per_axis", "length", "width", "height", "max", "fit"],
        default="per_axis",
        help="How to scale the mesh to the target box; uniform modes preserve the asset proportions.",
    )
    parser.add_argument("--material_shader", default="defaultUnlit")
    parser.add_argument("--texture_image_path", default=None)
    parser.add_argument("--depth_epsilon", type=float, default=0.5)
    parser.add_argument(
        "--replacement_diff_threshold",
        type=float,
        default=8.0,
        help="RGB mean-abs-diff threshold used to estimate the removed-instance silhouette.",
    )
    parser.add_argument(
        "--replacement_mask_dilate",
        type=int,
        default=4,
        help="Binary dilation radius applied to the original-vs-background diff mask.",
    )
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
        "--disable_scene_depth_occlusion",
        action="store_true",
        help="If set, composites mesh on top without comparing against OmniRe depth.",
    )
    parser.add_argument(
        "--disable_replacement_diff_mask",
        action="store_true",
        help="If set, do not use original-vs-background diff as an occlusion bypass region.",
    )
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

    original_frame_count = int(getattr(dataset.pixel_source, "num_frames", 0))
    if original_frame_count <= 0:
        raise ValueError("dataset.pixel_source.num_frames is unavailable or non-positive")
    forecast_frame_indices = None
    if args.forecast_json is not None:
        forecast_frame_indices = _peek_forecast_frame_indices(args.forecast_json)
    novel_target_frames = None

    if forecast_frame_indices is not None:
        if any(idx < 0 or idx >= original_frame_count for idx in forecast_frame_indices):
            raise ValueError(
                "forecast frame_indices exceed dataset bounds: "
                f"min={min(forecast_frame_indices)}, max={max(forecast_frame_indices)}, "
                f"num_frames={original_frame_count}"
            )
        frame_indices = forecast_frame_indices
        slice_start = frame_indices[0]
        slice_end = frame_indices[-1] + 1
    else:
        slice_start = max(0, int(args.traj_slice_start))
        slice_end = int(args.traj_slice_end)
        if args.dataset_camera_id is not None:
            if slice_end == -1 or slice_end > original_frame_count:
                slice_end = original_frame_count
            if slice_end <= slice_start:
                raise ValueError(
                    f"Invalid dataset frame slice [{slice_start}, {slice_end}) for length {original_frame_count}"
                )
            frame_indices = list(range(slice_start, slice_end))
        else:
            novel_target_frames = (
                args.novel_target_frames
                if args.novel_target_frames is not None
                else args.target_frames
            )
            novel = dataset.get_novel_render_traj(
                traj_types=[args.traj_type], target_frames=novel_target_frames
            )
            full_traj = novel[args.traj_type]
            if slice_end == -1 or slice_end > full_traj.shape[0]:
                slice_end = full_traj.shape[0]
            if slice_end <= slice_start:
                raise ValueError(
                    f"Invalid trajectory slice [{slice_start}, {slice_end}) for length {full_traj.shape[0]}"
                )
            scaled_indices_full = np.linspace(0, original_frame_count - 1, novel_target_frames)
            frame_indices = scaled_indices_full[slice_start:slice_end].round().astype(np.int64).tolist()

    if args.dataset_camera_id is not None:
        if int(args.dataset_camera_id) in getattr(dataset.pixel_source, "camera_data", {}):
            render_data = _build_dataset_camera_render_data(
                dataset=dataset,
                camera_id=int(args.dataset_camera_id),
                frame_indices=frame_indices,
            )
        else:
            fallback_downscale = args.dataset_camera_downscale_when_loading
            if fallback_downscale is None:
                fallback_downscale = float(cfg.data.pixel_source.downscale_when_loading[0])
            render_data = _build_waymo_external_camera_render_data(
                dataset=dataset,
                camera_id=int(args.dataset_camera_id),
                frame_indices=frame_indices,
                reference_camera_id=int(args.dataset_camera_img_idx_ref_camera_id),
                downscale_when_loading=float(fallback_downscale),
            )
    else:
        if forecast_frame_indices is not None:
            novel_target_frames = original_frame_count
            novel = dataset.get_novel_render_traj(
                traj_types=[args.traj_type], target_frames=novel_target_frames
            )
            full_traj = novel[args.traj_type]
            traj = full_traj[frame_indices].to(
                getattr(dataset.pixel_source, "device", torch.device("cpu"))
            )
        else:
            traj = full_traj[slice_start:slice_end].to(
                getattr(dataset.pixel_source, "device", torch.device("cpu"))
            )
        render_data = dataset.prepare_novel_view_render_data(traj)
        # prepare_novel_view_render_data() assigns frame_idx/normed_time over the
        # sliced trajectory length. For mid-clip rendering we must remap these
        # temporal fields back to the original dataset frame ids; otherwise dynamic
        # RigidNodes use the wrong poses even though the camera path is sliced.
        for frame_data, ds_idx in zip(render_data, frame_indices):
            image_infos = frame_data["image_infos"]
            image_infos["frame_idx"].fill_(int(ds_idx))
            normed_time = float(
                trainer.normalized_timestamps[int(ds_idx)].detach().cpu().item()
            )
            image_infos["normed_time"].fill_(normed_time)
    frame_metas = [_extract_frame_meta(frame_data) for frame_data in render_data]

    rigid = trainer.models.get("RigidNodes")
    if rigid is None:
        raise KeyError(
            f"Trainer has no 'RigidNodes' model. Available model keys: {list(trainer.models.keys())}"
        )
    num_instances = rigid.instances_fv.shape[1]
    if args.mode in {"replace", "remove"}:
        if args.replace_instance_id is None:
            raise ValueError("--replace_instance_id is required in replace/remove mode.")
        instance_id = args.replace_instance_id
        if not (0 <= instance_id < num_instances):
            raise ValueError(f"replace_instance_id {instance_id} out of range.")
        anchor_instance_id = instance_id
    else:
        if args.anchor_instance_id is None and args.replace_instance_id is None:
            raise ValueError(
                "Insertion mode requires --anchor_instance_id or --replace_instance_id."
            )
        anchor_instance_id = (
            args.anchor_instance_id
            if args.anchor_instance_id is not None
            else args.replace_instance_id
        )
        if not (0 <= anchor_instance_id < num_instances):
            raise ValueError(f"anchor_instance_id {anchor_instance_id} out of range.")
        instance_id = None

    if args.mode == "remove":
        centered_vertices = None
        faces = None
        colors = None
        canonical_extents = np.ones(3, dtype=np.float64)
    else:
        if args.mesh_path is None:
            raise ValueError("--mesh_path is required in replace/insert mode.")
        centered_vertices, faces, colors, canonical_extents = _load_and_prepare_mesh(
            args.mesh_path,
            args.target_triangles,
            args.texture_image_path,
            tuple(float(v) for v in args.mesh_pre_rotate_xyz_deg),
        )
    all_instance_sizes = rigid.instances_size.detach().cpu().numpy()
    all_instance_trans = rigid.instances_trans.detach().cpu().numpy()
    all_instance_quats = rigid.instances_quats.detach().cpu().numpy()
    all_instance_visible = rigid.instances_fv.detach().cpu().numpy()

    anchor_box_size = all_instance_sizes[anchor_instance_id]
    target_box_size = (
        np.asarray(args.insert_box_size, dtype=np.float64)
        if args.insert_box_size is not None
        else anchor_box_size
    )
    anchor_trans = all_instance_trans[:, anchor_instance_id]
    anchor_quats = all_instance_quats[:, anchor_instance_id]
    anchor_visible = all_instance_visible[:, anchor_instance_id]
    insert_local_offset = np.asarray(args.insert_local_offset, dtype=np.float64)
    insert_world_offset = np.asarray(args.insert_world_offset, dtype=np.float64)
    synthetic_world_velocity = np.asarray(args.synthetic_world_velocity, dtype=np.float64)
    synthetic_local_velocity = np.asarray(args.synthetic_local_velocity, dtype=np.float64)
    forecast = None
    forecast_target_positions = None
    forecast_target_yaw_deg = None
    forecast_neighbor_positions = {}
    forecast_neighbor_yaws = {}
    forecast_neighbor_summary = []
    if args.forecast_json is not None:
        forecast = _load_forecast_json(
            args.forecast_json,
            expected_frame_indices=[meta["frame_idx"] for meta in frame_metas],
        )
        forecast_target_positions = np.asarray(
            forecast["target_agent"]["world_positions_xyz"], dtype=np.float64
        )
        forecast_target_yaw_deg = np.asarray(
            forecast["target_agent"]["yaw_deg"], dtype=np.float64
        )
        if forecast_target_positions.shape[0] != len(frame_metas):
            raise ValueError(
                "forecast target trajectory length mismatch: "
                f"{forecast_target_positions.shape[0]} vs {len(frame_metas)}"
            )
        if not args.disable_forecast_neighbors:
            for neighbor in forecast.get("neighbors", []):
                ins_id = int(neighbor["instance_id"])
                pred_positions = np.asarray(
                    neighbor["predicted_positions_xyz"], dtype=np.float64
                )
                if pred_positions.shape[0] != len(frame_metas):
                    raise ValueError(
                        f"neighbor {ins_id} predicted length mismatch: "
                        f"{pred_positions.shape[0]} vs {len(frame_metas)}"
                    )
                forecast_neighbor_positions[ins_id] = pred_positions
                pred_yaw_deg = np.asarray(
                    neighbor.get("predicted_yaw_deg", []), dtype=np.float64
                )
                if pred_yaw_deg.shape[0] == len(frame_metas):
                    forecast_neighbor_yaws[ins_id] = pred_yaw_deg
                forecast_neighbor_summary.append(
                    {
                        "instance_id": ins_id,
                        "response_mode": neighbor.get("response_mode", "unknown"),
                        "min_distance_m": float(neighbor.get("min_distance_m", -1.0)),
                    }
                )

    mesh_scale_vector = _compute_mesh_scale(
        canonical_extents=canonical_extents,
        target_box_size=target_box_size,
        scale_mult=args.mesh_scale_mult,
        scale_mode=args.mesh_scale_mode,
    )

    print("[mesh] canonical_extents =", canonical_extents.tolist())
    print("[mesh] target_box_size   =", target_box_size.tolist())
    print("[mesh] mesh_scale_vector =", mesh_scale_vector.tolist())
    print("[mesh] mesh_pre_rotate   =", list(args.mesh_pre_rotate_xyz_deg))
    print("[mesh] mesh_yaw_offset   =", args.mesh_yaw_offset_deg)
    print("[mesh] trajectory_mode   =", args.trajectory_mode)
    print("[mesh] forecast_json     =", args.forecast_json)
    if args.mode == "insert":
        print("[mesh] synthetic_world_velocity =", synthetic_world_velocity.tolist())
        print("[mesh] synthetic_local_velocity =", synthetic_local_velocity.tolist())
        print("[mesh] synthetic_rotation_mode  =", args.synthetic_rotation_mode)
        if forecast_target_positions is not None:
            print("[mesh] using forecast target trajectory with", len(frame_metas), "frames")
        if forecast_neighbor_positions:
            print(
                "[mesh] using forecast neighbor overrides for instance ids =",
                sorted(forecast_neighbor_positions.keys()),
            )

    original_path = os.path.join(args.out_dir, args.original_mp4)
    replaced_path = os.path.join(args.out_dir, args.replaced_mp4)
    compare_path = os.path.join(args.out_dir, args.compare_mp4)
    mesh_only_path = os.path.join(args.out_dir, args.mesh_only_mp4)
    background_path = os.path.join(args.out_dir, args.background_mp4)

    original_writer = imageio.get_writer(original_path, mode="I", fps=args.fps)
    replaced_writer = imageio.get_writer(replaced_path, mode="I", fps=args.fps)
    compare_writer = imageio.get_writer(compare_path, mode="I", fps=args.fps)
    mesh_only_writer = imageio.get_writer(mesh_only_path, mode="I", fps=args.fps)
    background_writer = imageio.get_writer(background_path, mode="I", fps=args.fps)

    original_visibility = None
    if args.mode in {"replace", "remove"}:
        original_visibility = rigid.instances_fv[:, instance_id].clone()

    first_render_debug = None
    mesh_visible_pixel_counts: list[int] = []
    first_ds_frame = frame_metas[0]["frame_idx"]
    synthetic_start_translation = anchor_trans[first_ds_frame].astype(np.float64)
    synthetic_start_rot = _quat_wxyz_to_rotmat(anchor_quats[first_ds_frame])
    synthetic_start_yaw_deg = _rotation_to_yaw_deg(synthetic_start_rot)
    synthetic_fixed_rot = (
        _rotation_z(args.synthetic_fixed_yaw_deg)
        if args.synthetic_rotation_mode == "fixed_yaw"
        else synthetic_start_rot
    )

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
                render_frame_idx = int(trainer.cur_frame.detach().cpu().item())
                original_rgb = np.clip(
                    outputs_original["rgb"].detach().cpu().numpy() * 255.0,
                    0.0,
                    255.0,
                ).astype(np.uint8)
                original_depth = np.asarray(
                    outputs_original["depth"].detach().cpu().numpy()
                ).squeeze()

                if args.mode in {"replace", "remove"}:
                    rigid.instances_fv[:, instance_id] = False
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
                    bg_depth = np.asarray(
                        outputs_bg["depth"].detach().cpu().numpy()
                    ).squeeze()
                    rigid.instances_fv[:, instance_id] = original_visibility
                elif forecast_neighbor_positions:
                    restored_neighbor_positions = []
                    # RigidNodes can interpolate test/novel-frame poses from
                    # neighboring frames. Override every frame that can contribute
                    # to the current rendered pose; otherwise a current-frame-only
                    # write can be completely ignored by transform_means().
                    neighbor_pose_frame_indices = [render_frame_idx]
                    if bool(getattr(rigid, "in_test_set", False)):
                        prev_idx = render_frame_idx - 1
                        next_idx = render_frame_idx + 1
                        if prev_idx > 0 and next_idx < int(rigid.num_frames):
                            neighbor_pose_frame_indices = [
                                prev_idx,
                                render_frame_idx,
                                next_idx,
                            ]
                    for neighbor_instance_id, predicted_positions in forecast_neighbor_positions.items():
                        restored_entry = {"instance_id": neighbor_instance_id, "trans": []}
                        predicted_position = torch.as_tensor(
                            predicted_positions[frame_idx],
                            dtype=rigid.instances_trans.dtype,
                            device=rigid.instances_trans.device,
                        )
                        for pose_frame_idx in neighbor_pose_frame_indices:
                            restored_entry["trans"].append(
                                (
                                    pose_frame_idx,
                                    rigid.instances_trans[
                                        pose_frame_idx, neighbor_instance_id
                                    ]
                                    .detach()
                                    .clone(),
                                )
                            )
                            rigid.instances_trans[
                                pose_frame_idx, neighbor_instance_id
                            ] = predicted_position
                        if neighbor_instance_id in forecast_neighbor_yaws:
                            restored_entry["quat"] = []
                        restored_neighbor_positions.append(
                            restored_entry
                        )
                        if neighbor_instance_id in forecast_neighbor_yaws:
                            quat_wxyz = _yaw_deg_to_quat_wxyz(
                                float(forecast_neighbor_yaws[neighbor_instance_id][frame_idx])
                            )
                            quat_tensor = torch.as_tensor(
                                quat_wxyz,
                                dtype=rigid.instances_quats.dtype,
                                device=rigid.instances_quats.device,
                            )
                            for pose_frame_idx in neighbor_pose_frame_indices:
                                restored_entry["quat"].append(
                                    (
                                        pose_frame_idx,
                                        rigid.instances_quats[
                                            pose_frame_idx, neighbor_instance_id
                                        ]
                                        .detach()
                                        .clone(),
                                    )
                                )
                                rigid.instances_quats[
                                    pose_frame_idx, neighbor_instance_id
                                ] = quat_tensor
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
                    bg_depth = np.asarray(
                        outputs_bg["depth"].detach().cpu().numpy()
                    ).squeeze()
                    for restored_entry in restored_neighbor_positions:
                        neighbor_instance_id = restored_entry["instance_id"]
                        for pose_frame_idx, restored_trans in restored_entry["trans"]:
                            rigid.instances_trans[
                                pose_frame_idx, neighbor_instance_id
                            ] = restored_trans
                        if "quat" in restored_entry:
                            for pose_frame_idx, restored_quat in restored_entry["quat"]:
                                rigid.instances_quats[
                                    pose_frame_idx, neighbor_instance_id
                                ] = restored_quat
                else:
                    bg_rgb = original_rgb
                    bg_depth = original_depth

                if args.mode in {"insert", "remove"} or args.disable_replacement_diff_mask:
                    replacement_mask = np.zeros(bg_rgb.shape[:2], dtype=bool)
                else:
                    diff = np.abs(
                        original_rgb.astype(np.int16) - bg_rgb.astype(np.int16)
                    ).mean(axis=2)
                    replacement_mask = diff > args.replacement_diff_threshold
                    replacement_mask = _dilate_mask(
                        replacement_mask, args.replacement_mask_dilate
                    )

                anchor_is_visible = bool(anchor_visible[ds_frame_idx])
                should_render_insert = (
                    False
                    if args.mode == "remove"
                    else (
                        anchor_is_visible
                        if args.mode == "replace" or args.respect_anchor_visibility
                        else True
                    )
                )
                if not should_render_insert:
                    mesh_rgb = np.zeros_like(bg_rgb)
                    mesh_depth = np.full(bg_depth.shape, np.inf, dtype=np.float32)
                else:
                    anchor_rot = _quat_wxyz_to_rotmat(anchor_quats[ds_frame_idx])
                    if args.mode == "insert" and forecast_target_positions is not None:
                        obj_rot = _rotation_z(
                            float(forecast_target_yaw_deg[frame_idx] - args.mesh_yaw_offset_deg)
                        )
                        obj_translation = forecast_target_positions[frame_idx]
                        obj_to_world = np.eye(4, dtype=np.float64)
                        obj_to_world[:3, :3] = obj_rot
                        obj_to_world[:3, 3] = obj_translation
                    elif args.mode == "insert" and args.trajectory_mode == "synthetic_linear":
                        if args.synthetic_rotation_mode == "anchor_per_frame":
                            obj_rot = anchor_rot
                        else:
                            obj_rot = synthetic_fixed_rot
                        elapsed_seconds = float(frame_idx) / max(float(args.fps), 1.0)
                        velocity_world = synthetic_world_velocity + obj_rot @ synthetic_local_velocity
                        obj_translation = synthetic_start_translation + velocity_world * elapsed_seconds
                        obj_to_world = np.eye(4, dtype=np.float64)
                        obj_to_world[:3, :3] = obj_rot
                        obj_to_world[:3, 3] = obj_translation
                    else:
                        obj_rot = anchor_rot
                        obj_translation = anchor_trans[ds_frame_idx]
                        obj_to_world = _compose_obj_to_world(
                            rotation=obj_rot,
                            translation=obj_translation,
                            local_offset=insert_local_offset,
                            world_offset=insert_world_offset,
                    )
                    mesh_rgb, mesh_depth = _render_mesh_frame(
                        centered_vertices=centered_vertices,
                        faces=faces,
                        colors=colors,
                        canonical_extents=canonical_extents,
                        obj_to_world=obj_to_world,
                        target_box_size=target_box_size,
                        camera_to_world=meta["camera_to_world"],
                        intrinsics=meta["intrinsics"],
                        width=meta["width"],
                        height=meta["height"],
                        yaw_offset_deg=args.mesh_yaw_offset_deg,
                        scale_mult=args.mesh_scale_mult,
                        scale_mode=args.mesh_scale_mode,
                        material_shader=args.material_shader,
                    )
                    if first_render_debug is None:
                        first_render_debug = {
                            "frame_idx": int(frame_idx),
                            "dataset_frame_idx": int(ds_frame_idx),
                            "render_frame_idx": int(render_frame_idx),
                            "anchor_translation": anchor_trans[ds_frame_idx].tolist(),
                            "anchor_quat_wxyz": anchor_quats[ds_frame_idx].tolist(),
                            "anchor_rot": anchor_rot.tolist(),
                            "synthetic_start_translation": synthetic_start_translation.tolist(),
                            "synthetic_start_yaw_deg": synthetic_start_yaw_deg,
                            "obj_translation": obj_translation.tolist(),
                            "obj_rot": obj_rot.tolist(),
                            "obj_to_world": obj_to_world.tolist(),
                            "used_forecast_target": bool(forecast_target_positions is not None),
                        }
                        print(
                            "[mesh] first_render frame="
                            f"{frame_idx} dataset_frame={ds_frame_idx} "
                            f"render_frame={render_frame_idx}"
                        )
                        print(
                            "[mesh] first_render anchor_translation =",
                            anchor_trans[ds_frame_idx].tolist(),
                        )
                        print(
                            "[mesh] first_render anchor_quat_wxyz =",
                            anchor_quats[ds_frame_idx].tolist(),
                        )
                        print("[mesh] first_render obj_to_world =")
                        print(obj_to_world)

                mesh_mask = np.isfinite(mesh_depth) & (mesh_depth > 0.0)
                if not args.disable_scene_depth_occlusion:
                    scene_depth = np.asarray(bg_depth, dtype=np.float32)
                    scene_visible_mask = (scene_depth <= 0.0) | (
                        mesh_depth <= scene_depth + args.depth_epsilon
                    )
                    mesh_mask &= scene_visible_mask | replacement_mask
                mesh_visible_pixel_counts.append(int(mesh_mask.sum()))

                contact_mask = _estimate_contact_mask(mesh_mask, args.contact_band_height)
                shadow_alpha = _make_shadow_alpha(
                    contact_mask=contact_mask,
                    shadow_dx=args.shadow_dx,
                    shadow_dy=args.shadow_dy,
                    shadow_dilate=args.shadow_dilate,
                    shadow_blur=args.shadow_blur,
                    shadow_strength=args.shadow_strength,
                )
                feather_alpha = _make_feather_alpha(mesh_mask, args.edge_feather_radius)
                ring_mask = _compute_ring_mask(
                    mesh_mask,
                    inner_radius=args.harmonize_ring_inner,
                    outer_radius=args.harmonize_ring_outer,
                )
                mesh_rgb_harmonized = _harmonize_mesh_rgb(
                    mesh_rgb=mesh_rgb,
                    bg_rgb=bg_rgb,
                    mesh_mask=mesh_mask,
                    ring_mask=ring_mask,
                    harmonize_strength=args.harmonize_strength,
                )

                shadowed_bg = bg_rgb.astype(np.float32) * (1.0 - shadow_alpha[..., None])
                if args.mode == "remove":
                    replaced_rgb = bg_rgb
                else:
                    replaced_rgb = (
                        shadowed_bg * (1.0 - feather_alpha[..., None])
                        + mesh_rgb_harmonized.astype(np.float32) * feather_alpha[..., None]
                    )
                    replaced_rgb = np.clip(replaced_rgb, 0.0, 255.0).astype(np.uint8)
                compare_rgb = np.concatenate([original_rgb, replaced_rgb], axis=1)

                original_writer.append_data(original_rgb)
                replaced_writer.append_data(replaced_rgb)
                compare_writer.append_data(compare_rgb)
                mesh_only_writer.append_data(mesh_rgb)
                background_writer.append_data(bg_rgb)

                if frame_idx == 0:
                    _write_debug_images(
                        out_dir=args.out_dir,
                        original_rgb=original_rgb,
                        bg_rgb=bg_rgb,
                        mesh_rgb=mesh_rgb_harmonized,
                        composite_rgb=replaced_rgb,
                        mesh_mask=mesh_mask,
                        replacement_mask=replacement_mask,
                        contact_mask=contact_mask,
                        shadow_alpha=shadow_alpha,
                        feather_alpha=feather_alpha,
                    )
    finally:
        if args.mode in {"replace", "remove"} and original_visibility is not None:
            rigid.instances_fv[:, instance_id] = original_visibility
        original_writer.close()
        replaced_writer.close()
        compare_writer.close()
        mesh_only_writer.close()
        background_writer.close()

    manifest = {
        "mesh_path": os.path.abspath(args.mesh_path) if args.mesh_path is not None else None,
        "mode": args.mode,
        "replace_instance_id": instance_id,
        "anchor_instance_id": anchor_instance_id,
        "traj_type": args.traj_type,
        "target_frames": args.target_frames,
        "novel_target_frames": novel_target_frames,
        "traj_slice_start": slice_start,
        "traj_slice_end": slice_end,
        "fps": args.fps,
        "mesh_pre_rotate_xyz_deg": list(args.mesh_pre_rotate_xyz_deg),
        "mesh_yaw_offset_deg": args.mesh_yaw_offset_deg,
        "mesh_scale_mult": args.mesh_scale_mult,
        "mesh_scale_mode": args.mesh_scale_mode,
        "material_shader": args.material_shader,
        "texture_image_path": args.texture_image_path,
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
        "disable_scene_depth_occlusion": bool(args.disable_scene_depth_occlusion),
        "disable_replacement_diff_mask": bool(args.disable_replacement_diff_mask),
        "original_mp4": original_path,
        "replaced_mp4": replaced_path,
        "compare_mp4": compare_path,
        "mesh_only_mp4": mesh_only_path,
        "background_mp4": background_path,
        "mesh_visible_frame_count": int(sum(count > 0 for count in mesh_visible_pixel_counts)),
        "mesh_visible_frame_ratio": (
            float(sum(count > 0 for count in mesh_visible_pixel_counts) / len(mesh_visible_pixel_counts))
            if mesh_visible_pixel_counts
            else 0.0
        ),
        "mesh_visible_pixel_stats": {
            "min": int(min(mesh_visible_pixel_counts)) if mesh_visible_pixel_counts else 0,
            "max": int(max(mesh_visible_pixel_counts)) if mesh_visible_pixel_counts else 0,
            "mean": (
                float(sum(mesh_visible_pixel_counts) / len(mesh_visible_pixel_counts))
                if mesh_visible_pixel_counts
                else 0.0
            ),
        },
        "target_box_size": target_box_size.tolist(),
        "anchor_box_size": anchor_box_size.tolist(),
        "canonical_extents": canonical_extents.tolist(),
        "mesh_scale_vector": mesh_scale_vector.tolist(),
        "insert_local_offset": insert_local_offset.tolist(),
        "insert_world_offset": insert_world_offset.tolist(),
        "respect_anchor_visibility": bool(args.respect_anchor_visibility),
        "forecast_json": args.forecast_json,
        "forecast_neighbors_applied": not bool(args.disable_forecast_neighbors),
        "forecast_neighbor_summary": forecast_neighbor_summary,
        "trajectory_mode": args.trajectory_mode,
        "synthetic_rotation_mode": args.synthetic_rotation_mode,
        "synthetic_world_velocity": synthetic_world_velocity.tolist(),
        "synthetic_local_velocity": synthetic_local_velocity.tolist(),
        "synthetic_fixed_yaw_deg": args.synthetic_fixed_yaw_deg,
        "frame_indices": [meta["frame_idx"] for meta in frame_metas],
        "dataset_camera_ids": [meta["cam_id"] for meta in frame_metas],
        "dataset_camera_id": args.dataset_camera_id,
        "dataset_camera_img_idx_ref_camera_id": args.dataset_camera_img_idx_ref_camera_id,
        "dataset_camera_downscale_when_loading": args.dataset_camera_downscale_when_loading,
        "first_render_debug": first_render_debug,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[ok] saved original video: {original_path}")
    print(f"[ok] saved replaced video: {replaced_path}")
    print(f"[ok] saved compare video: {compare_path}")
    print(f"[ok] saved mesh-only video: {mesh_only_path}")
    print(f"[ok] saved background video: {background_path}")
    print(f"[ok] wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
