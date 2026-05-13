import argparse
import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw


OPENCV2DATASET = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=float,
)


@dataclass
class Candidate:
    area: float
    edge_margin: float
    instance_id: int
    frame_id: int
    camera_id: int
    distance: float
    clip_ratio: float
    bbox_xyxy: tuple[float, float, float, float]
    image_size: tuple[int, int]


def _get_corners(length: float, width: float, height: float) -> np.ndarray:
    return np.array(
        [
            [-length / 2, -length / 2, length / 2, length / 2, -length / 2, -length / 2, length / 2, length / 2],
            [width / 2, -width / 2, -width / 2, width / 2, width / 2, -width / 2, -width / 2, width / 2],
            [height / 2, height / 2, height / 2, height / 2, -height / 2, -height / 2, -height / 2, -height / 2],
        ],
        dtype=float,
    )


def _project_bbox(
    scene_dir: str,
    frame_id: int,
    camera_id: int,
    obj_to_world: np.ndarray,
    box_size: tuple[float, float, float],
) -> Candidate:
    length, width, height = box_size
    corners_world = obj_to_world[:3, :3] @ _get_corners(length, width, height) + obj_to_world[:3, 3:4]

    ego_to_world = np.loadtxt(os.path.join(scene_dir, "ego_pose", f"{frame_id:03d}.txt"))
    cam_to_ego = np.loadtxt(os.path.join(scene_dir, "extrinsics", f"{camera_id}.txt")) @ OPENCV2DATASET
    cam_to_world = ego_to_world @ cam_to_ego
    world_to_cam = np.linalg.inv(cam_to_world)
    corners_cam = world_to_cam[:3, :3] @ corners_world + world_to_cam[:3, 3:4]
    if corners_cam[2].max() <= 0:
        raise ValueError("Projected box is fully behind the camera.")

    fx, fy, cx, cy = np.loadtxt(os.path.join(scene_dir, "intrinsics", f"{camera_id}.txt"))[:4]
    points = np.array([[fx * x / z + cx, fy * y / z + cy] for x, y, z in corners_cam.T], dtype=float)

    image_path = os.path.join(scene_dir, "images", f"{frame_id:03d}_{camera_id}.jpg")
    width_px, height_px = Image.open(image_path).size
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    original_area = (x1 - x0) * (y1 - y0)
    clip_x0, clip_y0 = max(0.0, x0), max(0.0, y0)
    clip_x1, clip_y1 = min(width_px, x1), min(height_px, y1)
    clipped_area = max(0.0, clip_x1 - clip_x0) * max(0.0, clip_y1 - clip_y0)
    clip_ratio = clipped_area / max(original_area, 1e-6)
    distance = float(np.linalg.norm(obj_to_world[:3, 3] - cam_to_world[:3, 3]))
    edge_margin = min(clip_x0, clip_y0, width_px - clip_x1, height_px - clip_y1)
    return Candidate(
        area=clipped_area,
        edge_margin=edge_margin,
        instance_id=-1,
        frame_id=frame_id,
        camera_id=camera_id,
        distance=distance,
        clip_ratio=clip_ratio,
        bbox_xyxy=(clip_x0, clip_y0, clip_x1, clip_y1),
        image_size=(width_px, height_px),
    )


def _load_annotations(scene_dir: str) -> dict:
    with open(os.path.join(scene_dir, "instances", "instances_info.json")) as f:
        return json.load(f)


def _select_candidate(
    scene_dir: str,
    instance_id: int,
    frame_id: Optional[int],
    camera_id: Optional[int],
    min_clip_ratio: float,
    max_distance: float,
    min_area_ratio: float,
) -> Candidate:
    annotations = _load_annotations(scene_dir)
    instance = annotations[str(instance_id)]
    if instance["class_name"] != "Vehicle":
        raise ValueError(
            f"Instance {instance_id} is class={instance['class_name']!r}; current helper is intended for vehicles."
        )

    available_cam_ids = sorted(
        int(os.path.splitext(name)[0])
        for name in os.listdir(os.path.join(scene_dir, "intrinsics"))
        if name.endswith(".txt")
    )

    candidates: list[Candidate] = []
    frame_annotations = instance["frame_annotations"]
    for ann_idx, ann_frame in enumerate(frame_annotations["frame_idx"]):
        ann_frame = int(ann_frame)
        if frame_id is not None and ann_frame != frame_id:
            continue

        obj_to_world = np.array(frame_annotations["obj_to_world"][ann_idx], dtype=float)
        box_size = tuple(float(v) for v in frame_annotations["box_size"][ann_idx])
        for ann_cam in available_cam_ids:
            if camera_id is not None and ann_cam != camera_id:
                continue
            try:
                candidate = _project_bbox(scene_dir, ann_frame, ann_cam, obj_to_world, box_size)
            except ValueError:
                continue
            image_w, image_h = candidate.image_size
            if candidate.area <= 0:
                continue
            if candidate.area < image_w * image_h * min_area_ratio:
                continue
            if candidate.clip_ratio < min_clip_ratio:
                continue
            if candidate.distance > max_distance:
                continue
            candidate.instance_id = instance_id
            candidates.append(candidate)

    if not candidates:
        raise RuntimeError(
            f"No valid observation found for instance {instance_id} "
            f"(frame={frame_id}, camera={camera_id})."
        )
    candidates.sort(key=lambda item: (item.area, item.edge_margin), reverse=True)
    return candidates[0]


def _crop_with_padding(
    image: Image.Image,
    bbox_xyxy: tuple[float, float, float, float],
    padding: float,
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]:
    width, height = image.size
    x0, y0, x1, y1 = bbox_xyxy
    box_w = x1 - x0
    box_h = y1 - y0
    pad_x = int(round(box_w * padding))
    pad_y = int(round(box_h * padding))
    crop_x0 = max(0, int(np.floor(x0)) - pad_x)
    crop_y0 = max(0, int(np.floor(y0)) - pad_y)
    crop_x1 = min(width, int(np.ceil(x1)) + pad_x)
    crop_y1 = min(height, int(np.ceil(y1)) + pad_y)
    crop = image.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    inner_box = (
        int(np.floor(x0)) - crop_x0,
        int(np.floor(y0)) - crop_y0,
        int(np.ceil(x1)) - crop_x0,
        int(np.ceil(y1)) - crop_y0,
    )
    return crop, (crop_x0, crop_y0, crop_x1, crop_y1), inner_box


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a best Waymo vehicle observation and export a single-instance crop."
    )
    parser.add_argument("--scene_dir", required=True, help="Processed Waymo scene directory.")
    parser.add_argument("--instance_id", type=int, required=True, help="Instance id from instances_info.json.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--frame_id", type=int, default=None, help="Optional fixed frame id.")
    parser.add_argument("--camera_id", type=int, default=None, help="Optional fixed camera id.")
    parser.add_argument("--crop_padding", type=float, default=0.12, help="Relative padding around the projected bbox.")
    parser.add_argument("--min_clip_ratio", type=float, default=0.9)
    parser.add_argument("--max_distance", type=float, default=30.0)
    parser.add_argument("--min_area_ratio", type=float, default=0.03 ** 2)
    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    candidate = _select_candidate(
        scene_dir=scene_dir,
        instance_id=args.instance_id,
        frame_id=args.frame_id,
        camera_id=args.camera_id,
        min_clip_ratio=args.min_clip_ratio,
        max_distance=args.max_distance,
        min_area_ratio=args.min_area_ratio,
    )

    image_path = os.path.join(scene_dir, "images", f"{candidate.frame_id:03d}_{candidate.camera_id}.jpg")
    image = Image.open(image_path).convert("RGB")
    crop, crop_xyxy, inner_box = _crop_with_padding(image, candidate.bbox_xyxy, args.crop_padding)

    debug_full = image.copy()
    ImageDraw.Draw(debug_full).rectangle(candidate.bbox_xyxy, outline=(0, 255, 0), width=8)

    box_mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(box_mask).rectangle(inner_box, fill=255)

    debug_full_path = os.path.join(out_dir, "frame_with_box.jpg")
    crop_path = os.path.join(out_dir, "crop_rgb.png")
    mask_path = os.path.join(out_dir, "crop_box_mask.png")
    debug_full.save(debug_full_path)
    crop.save(crop_path)
    box_mask.save(mask_path)

    manifest = {
        "scene_dir": scene_dir,
        "image_path": image_path,
        "instance_id": candidate.instance_id,
        "frame_id": candidate.frame_id,
        "camera_id": candidate.camera_id,
        "distance": candidate.distance,
        "clip_ratio": candidate.clip_ratio,
        "projected_bbox_xyxy": [float(v) for v in candidate.bbox_xyxy],
        "crop_xyxy": [int(v) for v in crop_xyxy],
        "inner_box_xyxy": [int(v) for v in inner_box],
        "area": candidate.area,
        "edge_margin": candidate.edge_margin,
        "debug_full_path": debug_full_path,
        "crop_path": crop_path,
        "mask_path": mask_path,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
