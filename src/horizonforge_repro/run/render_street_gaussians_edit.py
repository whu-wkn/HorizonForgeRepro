import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def _parse_camera_ids(raw: Optional[str]) -> Optional[List[int]]:
    if raw is None or raw.strip() == "":
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _load_edits(args: argparse.Namespace) -> List[Dict]:
    if args.edit_json is not None:
        with open(args.edit_json, "r", encoding="utf-8") as f:
            return json.load(f)

    if args.track_id is None:
        return []

    offset_xyz = [0.0, 0.0, 0.0]
    if args.offset_xyz is not None:
        offset_xyz = [float(x.strip()) for x in args.offset_xyz.split(",")]
        if len(offset_xyz) != 3:
            raise ValueError("--offset_xyz must be dx,dy,dz")

    return [
        {
            "track_id": int(args.track_id),
            "frame_start": int(args.frame_start),
            "frame_end": int(args.frame_end),
            "offset_xyz": offset_xyz,
            "yaw_deg": float(args.yaw_deg),
        }
    ]


def _normalize_track_key(obj_info: Dict, track_id: int):
    if track_id in obj_info:
        return track_id
    track_id_str = str(track_id)
    if track_id_str in obj_info:
        return track_id_str
    raise KeyError(f"track_id {track_id} not found. Available keys example: {list(obj_info)[:10]}")


def _summarize_tracks(obj_info: Dict, obj_list: Iterable[str]) -> List[Dict]:
    available = set()
    for name in obj_list:
        try:
            available.add(int(name.split("_")[-1]))
        except ValueError:
            continue

    rows = []
    for key, meta in obj_info.items():
        track_id = int(key)
        start_frame = meta.get("start_frame")
        end_frame = meta.get("end_frame")
        start_frame_i = int(start_frame) if start_frame is not None else 0
        end_frame_i = int(end_frame) if end_frame is not None else 0
        rows.append(
            {
                "track_id": track_id,
                "class": meta.get("class"),
                "start_frame": start_frame_i if start_frame is not None else None,
                "end_frame": end_frame_i if end_frame is not None else None,
                "duration": end_frame_i - start_frame_i,
                "has_gaussian_asset": track_id in available,
            }
        )
    rows.sort(key=lambda x: (x["class"] != "vehicle", -x["duration"], x["track_id"]))
    return rows


def _apply_edits(model, edits: List[Dict]) -> List[Dict]:
    actor_pose = model.actor_pose
    if actor_pose is None:
        raise RuntimeError("This scene has no actor pose model; cannot edit tracked objects.")

    applied = []
    for edit in edits:
        track_id = int(edit["track_id"])
        key = _normalize_track_key(actor_pose.obj_info, track_id)
        track_idx = actor_pose.obj_info[key]["track_idx"]
        frame_start = max(0, int(edit.get("frame_start", 0)))
        frame_end = int(edit.get("frame_end", -1))
        if frame_end < 0:
            frame_end = int(track_idx[:, 0].max().item()) + 1

        mask = (track_idx[:, 0] >= frame_start) & (track_idx[:, 0] < frame_end)
        selected = track_idx[mask]
        if selected.numel() == 0:
            continue

        rows = selected[:, 0].long()
        cols = selected[:, 1].long()

        offset_xyz = edit.get("offset_xyz")
        if offset_xyz is not None:
            offset = actor_pose.input_trans.new_tensor(offset_xyz)
            if hasattr(actor_pose, "opt_trans"):
                actor_pose.opt_trans.data[rows, cols] += offset
            else:
                actor_pose.input_trans[rows, cols] += offset

        yaw_deg = float(edit.get("yaw_deg", 0.0) or 0.0)
        if abs(yaw_deg) > 0:
            # street_gaussians stores a z-rotation delta in a parameter that is later
            # passed through cos/sin directly, so we provide the half-angle here.
            theta = actor_pose.input_rots.new_tensor(math.radians(yaw_deg) / 2.0)
            if hasattr(actor_pose, "opt_rots"):
                actor_pose.opt_rots.data[rows, cols, 0] += theta

        applied.append(
            {
                "track_id": track_id,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "offset_xyz": offset_xyz,
                "yaw_deg": yaw_deg,
                "num_keyframes_touched": int(selected.shape[0]),
            }
        )
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edit a trained street_gaussians scene by changing tracked object motion and re-rendering."
    )
    parser.add_argument("--street_gaussians_root", required=True, help="Path to the local street_gaussians repo")
    parser.add_argument("--config", required=True, help="street_gaussians config yaml")
    parser.add_argument("--loaded_iter", type=int, default=50000, help="Checkpoint iteration to load")
    parser.add_argument("--edit_json", default=None, help="JSON list of edits")
    parser.add_argument("--track_id", type=int, default=None, help="Single-track shortcut")
    parser.add_argument("--offset_xyz", default=None, help="dx,dy,dz in scene coordinates")
    parser.add_argument("--yaw_deg", type=float, default=0.0, help="Yaw delta in degrees")
    parser.add_argument("--frame_start", type=int, default=0, help="First frame index to edit")
    parser.add_argument("--frame_end", type=int, default=-1, help="Exclusive frame end; -1 means until the track ends")
    parser.add_argument("--camera_ids", default="0", help="Comma-separated camera ids to render, e.g. 0 or 0,1,2")
    parser.add_argument("--max_frames", type=int, default=60, help="Maximum number of filtered frames to render")
    parser.add_argument("--save_images", action="store_true", help="Also save per-frame images")
    parser.add_argument("--out_dir", default=None, help="Override output directory")
    parser.add_argument("--list_tracks", action="store_true", help="Only print available tracks and exit")
    parser.add_argument(
        "--sg_opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra street_gaussians config overrides after --sg_opts",
    )
    args = parser.parse_args()

    sg_root = os.path.abspath(args.street_gaussians_root)
    os.environ["PWD"] = sg_root
    if sg_root not in sys.path:
        sys.path.insert(0, sg_root)

    sg_argv = [
        "sg_edit",
        "--config",
        os.path.abspath(args.config),
        "mode",
        "trajectory",
        "loaded_iter",
        str(args.loaded_iter),
    ]
    sg_argv.extend(args.sg_opts)
    sys.argv = sg_argv

    from tqdm import tqdm
    from lib.config import cfg
    from lib.datasets.dataset import Dataset
    from lib.models.scene import Scene
    from lib.models.street_gaussian_model import StreetGaussianModel
    from lib.models.street_gaussian_renderer import StreetGaussianRenderer
    from lib.visualizers.street_gaussian_visualizer import StreetGaussianVisualizer

    cfg.mode = "trajectory"
    dataset = Dataset()
    model = StreetGaussianModel(dataset.scene_info.metadata)
    scene = Scene(gaussians=model, dataset=dataset)

    track_rows = _summarize_tracks(dataset.scene_info.metadata["obj_meta"], model.obj_list)
    if args.list_tracks:
        for row in track_rows:
            print(json.dumps(row, ensure_ascii=True))
        return

    edits = _load_edits(args)
    if not edits:
        raise ValueError("Provide --edit_json or --track_id")
    applied = _apply_edits(model, edits)
    if not applied:
        raise RuntimeError("No edits were applied; check track_id and frame range.")

    edit_tag = Path(args.edit_json).stem if args.edit_json else f"track{args.track_id}"
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.join(cfg.model_path, "trajectory_edits", f"{edit_tag}_iter{scene.loaded_iter}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "applied_edits.json"), "w", encoding="utf-8") as f:
        json.dump(applied, f, indent=2)
    with open(os.path.join(out_dir, "track_summary.json"), "w", encoding="utf-8") as f:
        json.dump(track_rows, f, indent=2)

    camera_ids = _parse_camera_ids(args.camera_ids)
    cfg.render.save_image = bool(args.save_images)
    cfg.render.save_video = True

    renderer = StreetGaussianRenderer()
    visualizer = StreetGaussianVisualizer(out_dir)

    cameras = scene.getTrainCameras() + scene.getTestCameras()
    cameras = sorted(cameras, key=lambda x: x.id)
    if camera_ids is not None:
        camera_id_set = set(camera_ids)
        cameras = [cam for cam in cameras if int(cam.meta["cam"]) in camera_id_set]
    if args.max_frames > 0:
        cameras = cameras[: args.max_frames]
    if not cameras:
        raise RuntimeError("No cameras selected for rendering.")

    print(f"Rendering {len(cameras)} frames to {out_dir}")
    with torch.no_grad():
        for camera in tqdm(cameras, desc="Rendering edited trajectory"):
            result = renderer.render_all(camera, model)
            visualizer.visualize(result, camera)
    visualizer.summarize()
    print(f"Done. Outputs written to {out_dir}")


if __name__ == "__main__":
    import torch

    main()
