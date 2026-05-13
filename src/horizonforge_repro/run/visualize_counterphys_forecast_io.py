from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from horizonforge_repro.forecasting.counterphys_interactions import valid_position_mask


def _load_font(size: int = 18) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _project_box_to_image(
    obj_to_world: np.ndarray,
    box_lwh: np.ndarray,
    world_to_cam: np.ndarray,
    intrinsics: np.ndarray,
    scale_xy: tuple[float, float],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    fx, fy, cx, cy = intrinsics[:4]
    length, width, height = box_lwh
    corners = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                corners.append([sx * length, sy * width, sz * height, 1.0])
    corners = np.asarray(corners, dtype=np.float64)
    pts_cam = (world_to_cam @ (obj_to_world @ corners.T)).T[:, :3]

    uv = []
    for x, y, z in pts_cam:
        depth = -x
        if depth <= 1e-4:
            continue
        # Waymo/DriveStudio front-camera convention after ego@extrinsics:
        # forward is -x, image-right is -y, image-down is -z.
        u = fx * (-y) / depth + cx
        v = fy * (-z) / depth + cy
        uv.append((u * scale_xy[0], v * scale_xy[1]))
    if not uv:
        return None
    arr = np.asarray(uv, dtype=np.float64)
    x0, y0 = arr.min(axis=0)
    x1, y1 = arr.max(axis=0)
    w, h = image_size
    if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        return None
    return max(0.0, x0), max(0.0, y0), min(float(w - 1), x1), min(float(h - 1), y1)


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: tuple[int, int, int], font) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=color,
    )
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def _normalized_obj_to_world(obj_to_world: np.ndarray, ego_pose_start: np.ndarray) -> np.ndarray:
    return np.linalg.inv(ego_pose_start) @ obj_to_world


def _forecast_frame_to_dataset_frame(forecast: dict, local_frame_idx: int) -> int:
    frame_indices = forecast.get("frame_indices", [])
    if 0 <= local_frame_idx < len(frame_indices):
        return int(frame_indices[local_frame_idx])
    return int(local_frame_idx)


def _match_forecast_neighbors_to_scene_ids(scene_dir: Path, forecast: dict) -> dict[str, str]:
    instances_info = json.loads((scene_dir / "instances" / "instances_info.json").read_text())
    ego_pose_start = np.loadtxt(scene_dir / "ego_pose" / "000.txt")
    frame_indices = [int(x) for x in forecast.get("frame_indices", [])]
    if not frame_indices:
        return {}

    candidate_tracks: dict[str, np.ndarray] = {}
    for instance_id, info in instances_info.items():
        if info.get("class_name") != "Vehicle":
            continue
        ann = info.get("frame_annotations", {})
        frame_to_row = {
            int(frame_idx): row_idx
            for row_idx, frame_idx in enumerate(ann.get("frame_idx", []))
        }
        track = np.full((len(frame_indices), 3), np.nan, dtype=np.float64)
        for out_idx, dataset_frame_idx in enumerate(frame_indices):
            row_idx = frame_to_row.get(dataset_frame_idx)
            if row_idx is None:
                continue
            obj_to_world = np.asarray(ann["obj_to_world"][row_idx], dtype=np.float64).reshape(4, 4)
            obj_to_world = _normalized_obj_to_world(obj_to_world, ego_pose_start)
            track[out_idx] = obj_to_world[:3, 3]
        candidate_tracks[str(instance_id)] = track

    neighbor_candidates: list[tuple[float, str, str]] = []
    for neighbor in forecast.get("neighbors", []):
        internal_id = str(neighbor["instance_id"])
        original = np.asarray(neighbor.get("original_positions_xyz", []), dtype=np.float64)
        if original.ndim != 2 or original.shape[0] == 0:
            continue
        original = original[: len(frame_indices), :3]
        original_valid = valid_position_mask(original)
        if original_valid.sum() < 5:
            continue
        for scene_instance_id, track in candidate_tracks.items():
            track_valid = np.isfinite(track).all(axis=1)
            overlap = original_valid & track_valid
            if overlap.sum() < 5:
                continue
            error = float(np.linalg.norm(track[overlap, :2] - original[overlap, :2], axis=1).mean())
            neighbor_candidates.append((error, internal_id, scene_instance_id))

    matched: dict[str, str] = {}
    used_scene_ids: set[str] = set()
    for error, internal_id, scene_instance_id in sorted(neighbor_candidates, key=lambda row: row[0]):
        if error > 1.5:
            continue
        if internal_id in matched or scene_instance_id in used_scene_ids:
            continue
        matched[internal_id] = scene_instance_id
        used_scene_ids.add(scene_instance_id)
    return matched


def _annotate_vehicle_ids(
    base_image: Path,
    mesh_mask: Path | None,
    scene_dir: Path,
    forecast: dict,
    output_path: Path,
    local_frame_idx: int,
    cam_id: int,
) -> None:
    img = Image.open(base_image).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _load_font(18)
    small = _load_font(14)
    w, h = img.size

    instances_info = json.loads((scene_dir / "instances" / "instances_info.json").read_text())
    scene_neighbor_id_map = _match_forecast_neighbors_to_scene_ids(scene_dir, forecast)
    dataset_frame_idx = _forecast_frame_to_dataset_frame(forecast, local_frame_idx)
    ego_pose = np.loadtxt(scene_dir / "ego_pose" / f"{dataset_frame_idx:03d}.txt")
    extrinsics = np.loadtxt(scene_dir / "extrinsics" / f"{cam_id}.txt")
    intrinsics = np.loadtxt(scene_dir / "intrinsics" / f"{cam_id}.txt")
    world_to_cam = np.linalg.inv(ego_pose @ extrinsics)
    scale_xy = (w / 1920.0, h / 1280.0)

    neighbor_ids = set(scene_neighbor_id_map.values())
    rendered_ids = []
    for instance_id, info in instances_info.items():
        if info.get("class_name") != "Vehicle":
            continue
        ann = info.get("frame_annotations", {})
        frame_indices = ann.get("frame_idx", [])
        if dataset_frame_idx not in frame_indices:
            continue
        idx = frame_indices.index(dataset_frame_idx)
        obj_to_world = np.asarray(ann["obj_to_world"][idx], dtype=np.float64)
        box_lwh = np.asarray(ann["box_size"][idx], dtype=np.float64)
        bbox = _project_box_to_image(
            obj_to_world=obj_to_world,
            box_lwh=box_lwh,
            world_to_cam=world_to_cam,
            intrinsics=intrinsics,
            scale_xy=scale_xy,
            image_size=(w, h),
        )
        if bbox is None:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in bbox]
        if (x1 - x0) < 3 or (y1 - y0) < 3:
            continue
        color = (255, 180, 0) if instance_id in neighbor_ids else (80, 180, 255)
        width = 4 if instance_id in neighbor_ids else 2
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
        _draw_label(draw, (x0 + 2, max(0, y0 - 22)), f"id {instance_id}", color, font if instance_id in neighbor_ids else small)
        rendered_ids.append(instance_id)

    if mesh_mask and mesh_mask.exists():
        mask = np.asarray(Image.open(mesh_mask).convert("L")) > 0
        ys, xs = np.where(mask)
        if xs.size:
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            color = (255, 60, 60)
            draw.rectangle([int(x0), int(y0), int(x1), int(y1)], outline=color, width=5)
            _draw_label(draw, (int(x0) + 2, max(0, int(y0) - 25)), "inserted", color, font)

    legend = (
        f"Frame {local_frame_idx} -> dataset {dataset_frame_idx} | "
        "Red: inserted car | Orange: matched response neighbors | Blue: other visible vehicles"
    )
    draw.rectangle([8, 8, min(w - 8, 8 + 650), 38], fill=(0, 0, 0))
    draw.text((14, 13), legend, fill=(255, 255, 255), font=small)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def _as_array(points, dims: int = 3) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr[:, :dims]


def _plot_forecast_io(forecast: dict, output_path: Path) -> None:
    target = _as_array(forecast["target_agent"]["world_positions_xyz"])
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.plot(target[:, 0], target[:, 1], "-", color="crimson", lw=3, label="inserted target output")
    ax.scatter(target[0, 0], target[0, 1], c="crimson", marker="o", s=70)
    ax.scatter(target[-1, 0], target[-1, 1], c="crimson", marker="*", s=120)
    ax.text(target[0, 0], target[0, 1], " inserted/start", color="crimson", fontsize=10, weight="bold")

    cmap = plt.get_cmap("tab10")
    for idx, neighbor in enumerate(forecast.get("neighbors", [])):
        color = cmap(idx % 10)
        iid = neighbor["instance_id"]
        hist = np.asarray(neighbor.get("history_positions_xyz", []), dtype=np.float64)
        orig = _as_array(neighbor["original_positions_xyz"])
        pred = _as_array(neighbor["predicted_positions_xyz"])
        interaction_label = neighbor.get("interaction_label", "")
        scene_instance_id = neighbor.get("scene_instance_id")
        if hist.size:
            ax.plot(hist[:, 0], hist[:, 1], "--", color=color, alpha=0.55, lw=1.5)
        ax.plot(orig[:, 0], orig[:, 1], ":", color=color, alpha=0.55, lw=2)
        label = f"id {iid}"
        if scene_instance_id is not None:
            label = f"{label}/scene{scene_instance_id}"
        label = f"{label} predicted"
        if interaction_label:
            label = f"{label} ({interaction_label})"
        ax.plot(pred[:, 0], pred[:, 1], "-", color=color, lw=2.5, label=label)
        ax.scatter(pred[0, 0], pred[0, 1], c=[color], s=40)
        point_label = f"id {iid}"
        if scene_instance_id is not None:
            point_label = f"{point_label}/s{scene_instance_id}"
        ax.text(pred[0, 0], pred[0, 1], f" {point_label}", color=color, fontsize=10, weight="bold")

    ax.set_title("CounterPhys trajectory model I/O (top-down, meters)")
    ax.set_xlabel("world X (m)")
    ax.set_ylabel("world Y (m)")
    ax.grid(True, alpha=0.25)
    ax.axis("equal")
    ax.legend(loc="best", fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _format_point(point: list[float] | np.ndarray) -> str:
    vals = [float(x) for x in point[:3]]
    return f"({vals[0]:.2f}, {vals[1]:.2f}, {vals[2]:.2f})"


def _write_summary(forecast: dict, output_path: Path) -> None:
    target = forecast["target_agent"]
    target_pos = target["world_positions_xyz"]
    target_yaw = target.get("yaw_deg", [])
    lines = []
    lines.append("CounterPhys 轨迹模型输入/输出摘要")
    lines.append("=" * 48)
    lines.append("")
    lines.append("模型输入:")
    lines.append(f"- 插入车目标轨迹条件: {len(target_pos)} 帧 target_agent.world_positions_xyz")
    lines.append(f"- 目标车首帧/中帧/末帧: {_format_point(target_pos[0])} -> {_format_point(target_pos[len(target_pos)//2])} -> {_format_point(target_pos[-1])}")
    if target_yaw:
        lines.append(f"- 目标车 yaw 首/中/末: {target_yaw[0]:.2f} / {target_yaw[len(target_yaw)//2]:.2f} / {target_yaw[-1]:.2f} deg")
    lines.append(f"- 需要响应预测的邻车 ID: {[n['instance_id'] for n in forecast.get('neighbors', [])]}")
    if forecast.get("interaction_summary"):
        lines.append(f"- interaction_summary: {json.dumps(forecast['interaction_summary'], ensure_ascii=False)}")
    lines.append("")
    lines.append("模型输出:")
    for neighbor in forecast.get("neighbors", []):
        iid = neighbor["instance_id"]
        pred = neighbor["predicted_positions_xyz"]
        orig = neighbor["original_positions_xyz"]
        hist = neighbor.get("history_positions_xyz", [])
        mode = neighbor.get("response_mode", "unknown")
        interaction_label = neighbor.get("interaction_label", "")
        interaction_risk_level = neighbor.get("interaction_risk_level", "")
        min_dist = neighbor.get("min_distance_m", None)
        lines.append(f"- id {iid}:")
        if neighbor.get("scene_instance_id") is not None:
            lines.append(f"  scene_instance_id: {neighbor.get('scene_instance_id')}")
        lines.append(f"  response_mode: {mode}")
        if interaction_label:
            lines.append(f"  interaction_label: {interaction_label}")
        if interaction_risk_level:
            lines.append(f"  interaction_risk_level: {interaction_risk_level}")
        if min_dist is not None:
            lines.append(f"  min_distance_to_inserted: {float(min_dist):.3f} m")
        if hist:
            lines.append(f"  history last: {_format_point(hist[-1])}")
        lines.append(f"  original future: {_format_point(orig[0])} -> {_format_point(orig[len(orig)//2])} -> {_format_point(orig[-1])}")
        lines.append(f"  predicted future: {_format_point(pred[0])} -> {_format_point(pred[len(pred)//2])} -> {_format_point(pred[-1])}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_full_table(forecast: dict, output_path: Path) -> None:
    target = np.asarray(forecast["target_agent"]["world_positions_xyz"], dtype=np.float64)
    target_yaw = np.asarray(forecast["target_agent"].get("yaw_deg", []), dtype=np.float64)
    frame_indices = forecast.get("frame_indices", list(range(target.shape[0])))

    lines = []
    lines.append("CounterPhys 逐帧轨迹表")
    lines.append("=" * 48)
    lines.append("字段: local_frame, dataset_frame, agent_id, kind, x, y, z, yaw_deg")
    lines.append("")

    for idx in range(target.shape[0]):
        frame = frame_indices[idx] if idx < len(frame_indices) else idx
        yaw = target_yaw[idx] if idx < target_yaw.shape[0] else float("nan")
        x, y, z = target[idx, :3]
        lines.append(
            f"{idx:03d}, {frame:03d}, inserted, target, {x:.4f}, {y:.4f}, {z:.4f}, {yaw:.2f}"
        )

    for neighbor in forecast.get("neighbors", []):
        iid = neighbor["instance_id"]
        orig = np.asarray(neighbor["original_positions_xyz"], dtype=np.float64)
        pred = np.asarray(neighbor["predicted_positions_xyz"], dtype=np.float64)
        pred_yaw = np.asarray(neighbor.get("predicted_yaw_deg", []), dtype=np.float64)
        lines.append("")
        lines.append(
            f"# neighbor id {iid}, response_mode={neighbor.get('response_mode', 'unknown')}, "
            f"interaction_label={neighbor.get('interaction_label', 'unknown')}"
        )
        for idx in range(min(orig.shape[0], pred.shape[0])):
            frame = frame_indices[idx] if idx < len(frame_indices) else idx
            ox, oy, oz = orig[idx, :3]
            px, py, pz = pred[idx, :3]
            yaw = pred_yaw[idx] if idx < pred_yaw.shape[0] else float("nan")
            lines.append(
                f"{idx:03d}, {frame:03d}, {iid}, original, {ox:.4f}, {oy:.4f}, {oz:.4f}, nan"
            )
            lines.append(
                f"{idx:03d}, {frame:03d}, {iid}, predicted, {px:.4f}, {py:.4f}, {pz:.4f}, {yaw:.2f}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CounterPhys forecast input/output and vehicle IDs.")
    parser.add_argument("--forecast_json", required=True)
    parser.add_argument("--render_dir", required=True)
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--frame_idx", type=int, default=0)
    parser.add_argument("--cam_id", type=int, default=0)
    args = parser.parse_args()

    forecast = json.loads(Path(args.forecast_json).read_text(encoding="utf-8"))
    matched_scene_ids = _match_forecast_neighbors_to_scene_ids(Path(args.scene_dir), forecast)
    if matched_scene_ids:
        for neighbor in forecast.get("neighbors", []):
            scene_instance_id = matched_scene_ids.get(str(neighbor.get("instance_id")))
            if scene_instance_id is not None:
                neighbor["scene_instance_id"] = int(scene_instance_id)
    render_dir = Path(args.render_dir)
    out_dir = Path(args.out_dir)
    debug_dir = render_dir / "debug_frames"
    base_image = debug_dir / f"composite_{args.frame_idx:03d}.png"
    mesh_mask = debug_dir / f"mesh_mask_{args.frame_idx:03d}.png"
    if not base_image.exists():
        base_image = debug_dir / "composite_000.png"
    if not mesh_mask.exists():
        mesh_mask = None

    _annotate_vehicle_ids(
        base_image=base_image,
        mesh_mask=mesh_mask,
        scene_dir=Path(args.scene_dir),
        forecast=forecast,
        output_path=out_dir / "vehicle_id_annotated_frame000.png",
        local_frame_idx=args.frame_idx,
        cam_id=args.cam_id,
    )
    _plot_forecast_io(forecast, out_dir / "trajectory_io_overview.png")
    _write_summary(forecast, out_dir / "trajectory_io_summary.txt")
    _write_full_table(forecast, out_dir / "trajectory_io_full_table.txt")
    print(out_dir)


if __name__ == "__main__":
    main()
