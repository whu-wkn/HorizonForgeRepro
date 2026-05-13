import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from horizonforge_repro.run.extract_waymo_instance_crop import (
    OPENCV2DATASET,
    _crop_with_padding,
    _load_annotations,
    _project_bbox,
)


VIEW_TARGET_DEG = {
    "front": 0.0,
    "left": 90.0,
    "back": 180.0,
    "right": -90.0,
}


@dataclass
class ViewCandidate:
    view_tag: str
    frame_id: int
    camera_id: int
    area: float
    clip_ratio: float
    distance: float
    rel_deg: float
    angle_error_deg: float
    edge_margin: float
    bbox_xyxy: tuple[float, float, float, float]
    image_size: tuple[int, int]
    score: float


def _wrap_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _vehicle_heading_deg(obj_to_world: np.ndarray) -> float:
    return math.degrees(math.atan2(obj_to_world[1, 0], obj_to_world[0, 0]))


def _relative_view_deg(scene_dir: str, frame_id: int, camera_id: int, obj_to_world: np.ndarray) -> float:
    ego_to_world = np.loadtxt(os.path.join(scene_dir, "ego_pose", f"{frame_id:03d}.txt"))
    cam_to_ego = np.loadtxt(os.path.join(scene_dir, "extrinsics", f"{camera_id}.txt")) @ OPENCV2DATASET
    cam_to_world = ego_to_world @ cam_to_ego
    cam_pos = cam_to_world[:3, 3]
    obj_pos = obj_to_world[:3, 3]
    view_vec = cam_pos - obj_pos
    view_yaw_deg = math.degrees(math.atan2(view_vec[1], view_vec[0]))
    heading_deg = _vehicle_heading_deg(obj_to_world)
    return _wrap_deg(view_yaw_deg - heading_deg)


def _candidate_score(angle_error_deg: float, area: float, distance: float, clip_ratio: float) -> float:
    # Favor the correct canonical view first, then prefer large/close/high-clip observations.
    return (
        -6.0 * angle_error_deg
        + 0.00008 * area
        - 0.18 * distance
        + 2.0 * clip_ratio
    )


def _enumerate_candidates(
    scene_dir: str,
    instance_id: int,
    min_area: float,
    min_clip_ratio: float,
) -> list[ViewCandidate]:
    annotations = _load_annotations(scene_dir)
    instance = annotations[str(instance_id)]
    if instance["class_name"] != "Vehicle":
        raise ValueError(
            f"Instance {instance_id} is class={instance['class_name']!r}; multiview helper is intended for vehicles."
        )

    available_cam_ids = sorted(
        int(os.path.splitext(name)[0])
        for name in os.listdir(os.path.join(scene_dir, "intrinsics"))
        if name.endswith(".txt")
    )

    results: list[ViewCandidate] = []
    frame_annotations = instance["frame_annotations"]
    for ann_idx, frame_id in enumerate(frame_annotations["frame_idx"]):
        obj_to_world = np.array(frame_annotations["obj_to_world"][ann_idx], dtype=float)
        box_size = tuple(float(v) for v in frame_annotations["box_size"][ann_idx])
        rel_deg = None
        for camera_id in available_cam_ids:
            try:
                cand = _project_bbox(scene_dir, int(frame_id), int(camera_id), obj_to_world, box_size)
            except Exception:
                continue
            if cand.area < min_area or cand.clip_ratio < min_clip_ratio:
                continue
            if rel_deg is None:
                rel_deg = _relative_view_deg(scene_dir, int(frame_id), int(camera_id), obj_to_world)
            else:
                rel_deg = _relative_view_deg(scene_dir, int(frame_id), int(camera_id), obj_to_world)
            for view_tag, target_deg in VIEW_TARGET_DEG.items():
                angle_error_deg = abs(_wrap_deg(rel_deg - target_deg))
                score = _candidate_score(angle_error_deg, cand.area, cand.distance, cand.clip_ratio)
                results.append(
                    ViewCandidate(
                        view_tag=view_tag,
                        frame_id=int(frame_id),
                        camera_id=int(camera_id),
                        area=float(cand.area),
                        clip_ratio=float(cand.clip_ratio),
                        distance=float(cand.distance),
                        rel_deg=float(rel_deg),
                        angle_error_deg=float(angle_error_deg),
                        edge_margin=float(cand.edge_margin),
                        bbox_xyxy=cand.bbox_xyxy,
                        image_size=cand.image_size,
                        score=float(score),
                    )
                )
    return results


def _select_best_per_view(
    candidates: list[ViewCandidate],
    target_views: list[str],
    max_angle_error_deg: float,
    allow_partial: bool,
) -> dict[str, ViewCandidate]:
    selected: dict[str, ViewCandidate] = {}
    for view_tag in target_views:
        pool = [cand for cand in candidates if cand.view_tag == view_tag]
        if not pool:
            continue
        pool.sort(key=lambda c: (c.angle_error_deg, -c.area, c.distance))
        within_tol = [cand for cand in pool if cand.angle_error_deg <= max_angle_error_deg]
        if not within_tol:
            if allow_partial:
                continue
            chosen = pool[0]
            raise RuntimeError(
                f"No {view_tag} observation found within angle tolerance {max_angle_error_deg:.1f} deg. "
                f"Best candidate had error {chosen.angle_error_deg:.1f} deg."
            )
        chosen = max(within_tol, key=lambda c: c.score)
        selected[view_tag] = chosen
    if not selected:
        raise RuntimeError("No multiview candidates were selected.")
    return selected


def _save_selected_views(
    scene_dir: str,
    selected: dict[str, ViewCandidate],
    out_dir: str,
    crop_padding: float,
) -> dict:
    views_dir = os.path.join(out_dir, "views")
    os.makedirs(views_dir, exist_ok=True)

    manifest = {
        "scene_dir": os.path.abspath(scene_dir),
        "views": {},
    }
    for view_tag, cand in selected.items():
        image_path = os.path.join(scene_dir, "images", f"{cand.frame_id:03d}_{cand.camera_id}.jpg")
        image = Image.open(image_path).convert("RGB")
        crop, crop_xyxy, inner_box = _crop_with_padding(image, cand.bbox_xyxy, crop_padding)

        debug_full = image.copy()
        ImageDraw.Draw(debug_full).rectangle(cand.bbox_xyxy, outline=(0, 255, 0), width=8)
        ImageDraw.Draw(debug_full).text((20, 20), f"{view_tag} rel={cand.rel_deg:.1f}", fill=(255, 255, 0))

        crop_path = os.path.join(views_dir, f"{view_tag}_crop.png")
        debug_path = os.path.join(views_dir, f"{view_tag}_frame_with_box.jpg")
        crop.save(crop_path)
        debug_full.save(debug_path)

        view_info = asdict(cand)
        view_info.update(
            {
                "image_path": image_path,
                "crop_path": crop_path,
                "debug_full_path": debug_path,
                "crop_xyxy": [int(v) for v in crop_xyxy],
                "inner_box_xyxy": [int(v) for v in inner_box],
            }
        )
        manifest["views"][view_tag] = view_info

    with open(os.path.join(out_dir, "multiview_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract multiview crops for a Waymo vehicle instance using canonical front/left/back/right buckets."
    )
    parser.add_argument("--scene_dir", required=True, help="Processed Waymo scene directory.")
    parser.add_argument("--instance_id", type=int, required=True, help="Instance id from instances_info.json.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument(
        "--target_views",
        default="front,right,back,left",
        help="Comma-separated canonical view tags to search, e.g. front,right or front,left,back.",
    )
    parser.add_argument(
        "--max_angle_error_deg",
        type=float,
        default=35.0,
        help="Maximum angular error for accepting a canonical view without fallback.",
    )
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="Allow emitting only the views that can be matched well. Otherwise all requested views must satisfy the tolerance.",
    )
    parser.add_argument("--crop_padding", type=float, default=0.12)
    parser.add_argument("--min_area", type=float, default=1500.0)
    parser.add_argument("--min_clip_ratio", type=float, default=0.7)
    args = parser.parse_args()

    scene_dir = os.path.abspath(args.scene_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    target_views = [tag.strip() for tag in args.target_views.split(",") if tag.strip()]
    unknown = [tag for tag in target_views if tag not in VIEW_TARGET_DEG]
    if unknown:
        raise ValueError(f"Unknown target views: {unknown}. Supported: {sorted(VIEW_TARGET_DEG)}")

    candidates = _enumerate_candidates(
        scene_dir=scene_dir,
        instance_id=args.instance_id,
        min_area=args.min_area,
        min_clip_ratio=args.min_clip_ratio,
    )
    selected = _select_best_per_view(
        candidates=candidates,
        target_views=target_views,
        max_angle_error_deg=args.max_angle_error_deg,
        allow_partial=args.allow_partial,
    )
    manifest = _save_selected_views(
        scene_dir=scene_dir,
        selected=selected,
        out_dir=out_dir,
        crop_padding=args.crop_padding,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
