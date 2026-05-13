import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class AgentTrack:
    instance_id: str
    class_name: str
    frame_idx: np.ndarray
    obj_to_world: np.ndarray  # [T, 4, 4]
    box_size: np.ndarray  # [T, 3]


def _rotation_to_yaw_deg(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))


def _load_tracks(scene_dir: str) -> Dict[str, AgentTrack]:
    path = os.path.join(scene_dir, "instances", "instances_info.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tracks: Dict[str, AgentTrack] = {}
    for instance_id, entry in raw.items():
        ann = entry.get("frame_annotations", {})
        frame_idx = np.asarray(ann.get("frame_idx", []), dtype=np.int64)
        obj_to_world = np.asarray(ann.get("obj_to_world", []), dtype=np.float64)
        box_size = np.asarray(ann.get("box_size", []), dtype=np.float64)
        if len(frame_idx) == 0 or obj_to_world.size == 0:
            continue
        tracks[instance_id] = AgentTrack(
            instance_id=str(instance_id),
            class_name=str(entry.get("class_name", "")),
            frame_idx=frame_idx,
            obj_to_world=obj_to_world,
            box_size=box_size,
        )
    return tracks


def _index_track(track: AgentTrack) -> Dict[int, int]:
    return {int(frame): i for i, frame in enumerate(track.frame_idx.tolist())}


def _extract_window(track: AgentTrack, center_frame: int, history_frames: int, future_frames: int) -> Optional[np.ndarray]:
    start = center_frame - history_frames + 1
    end = center_frame + future_frames
    needed = list(range(start, end + 1))
    index = _index_track(track)
    if any(frame not in index for frame in needed):
        return None
    rows = [track.obj_to_world[index[frame]] for frame in needed]
    return np.asarray(rows, dtype=np.float64)


def _extract_box_window(track: AgentTrack, center_frame: int, history_frames: int, future_frames: int) -> Optional[np.ndarray]:
    start = center_frame - history_frames + 1
    end = center_frame + future_frames
    needed = list(range(start, end + 1))
    index = _index_track(track)
    if any(frame not in index for frame in needed):
        return None
    rows = [track.box_size[index[frame]] for frame in needed]
    return np.asarray(rows, dtype=np.float64)


def _transform_points_to_local(points_world: np.ndarray, ref_pose: np.ndarray) -> np.ndarray:
    ref_rot = ref_pose[:3, :3]
    ref_t = ref_pose[:3, 3]
    return (points_world - ref_t[None, :]) @ ref_rot


def _window_to_states(window_obj_to_world: np.ndarray, ref_pose: np.ndarray) -> dict:
    positions_world = window_obj_to_world[:, :3, 3]
    positions_local = _transform_points_to_local(positions_world, ref_pose)
    yaw_deg = np.asarray(
        [_rotation_to_yaw_deg(window_obj_to_world[i, :3, :3]) for i in range(window_obj_to_world.shape[0])],
        dtype=np.float64,
    )
    return {
        "positions_world_xyz": positions_world.tolist(),
        "positions_local_xyz": positions_local.tolist(),
        "yaw_deg": yaw_deg.tolist(),
    }


def _sample_center_frames(track: AgentTrack, history_frames: int, future_frames: int, stride: int) -> List[int]:
    start = int(track.frame_idx.min()) + history_frames - 1
    end = int(track.frame_idx.max()) - future_frames
    if end < start:
        return []
    return list(range(start, end + 1, stride))


def _find_neighbors(
    tracks: Dict[str, AgentTrack],
    target_id: str,
    center_frame: int,
    history_frames: int,
    future_frames: int,
    neighbor_top_k: int,
    min_overlap_frames: int,
) -> List[dict]:
    target_track = tracks[target_id]
    target_index = _index_track(target_track)
    target_center_i = target_index[center_frame]
    target_center_pose = target_track.obj_to_world[target_center_i]
    target_center_xy = target_center_pose[:2, 3]

    scored = []
    for instance_id, track in tracks.items():
        if instance_id == target_id or track.class_name != "Vehicle":
            continue
        index = _index_track(track)
        if center_frame not in index:
            continue
        overlap = 0
        for frame in range(center_frame - history_frames + 1, center_frame + future_frames + 1):
            if frame in index:
                overlap += 1
        if overlap < min_overlap_frames:
            continue
        center_pose = track.obj_to_world[index[center_frame]]
        d = float(np.linalg.norm(center_pose[:2, 3] - target_center_xy))
        scored.append((d, instance_id))

    scored.sort(key=lambda x: x[0])
    neighbors: List[dict] = []
    for _, instance_id in scored[:neighbor_top_k]:
        track = tracks[instance_id]
        window = _extract_window(track, center_frame, history_frames, future_frames)
        box_window = _extract_box_window(track, center_frame, history_frames, future_frames)
        if window is None or box_window is None:
            continue
        neighbors.append(
            {
                "instance_id": instance_id,
                "class_name": track.class_name,
                "states": _window_to_states(window, target_center_pose),
                "box_size_xyz": box_window.tolist(),
            }
        )
    return neighbors


def export_scene(
    scene_dir: str,
    history_frames: int,
    future_frames: int,
    stride: int,
    neighbor_top_k: int,
    min_overlap_frames: int,
    out_path: str,
) -> dict:
    tracks = _load_tracks(scene_dir)
    samples = []

    for instance_id, track in tracks.items():
        if track.class_name != "Vehicle":
            continue
        center_frames = _sample_center_frames(track, history_frames, future_frames, stride)
        for center_frame in center_frames:
            window = _extract_window(track, center_frame, history_frames, future_frames)
            box_window = _extract_box_window(track, center_frame, history_frames, future_frames)
            if window is None or box_window is None:
                continue
            center_pose = track.obj_to_world[_index_track(track)[center_frame]]
            neighbors = _find_neighbors(
                tracks=tracks,
                target_id=instance_id,
                center_frame=center_frame,
                history_frames=history_frames,
                future_frames=future_frames,
                neighbor_top_k=neighbor_top_k,
                min_overlap_frames=min_overlap_frames,
            )
            if not neighbors:
                continue

            sample = {
                "scene_id": os.path.basename(scene_dir.rstrip("/")),
                "target_instance_id": instance_id,
                "center_frame": center_frame,
                "history_frames": history_frames,
                "future_frames": future_frames,
                "target": {
                    "class_name": track.class_name,
                    "states": _window_to_states(window, center_pose),
                    "box_size_xyz": box_window.tolist(),
                },
                "neighbors": neighbors,
            }
            samples.append(sample)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"samples": samples}, f, indent=2)

    summary = {
        "scene_id": os.path.basename(scene_dir.rstrip("/")),
        "num_tracks": len(tracks),
        "num_vehicle_tracks": sum(1 for t in tracks.values() if t.class_name == "Vehicle"),
        "num_samples": len(samples),
        "history_frames": history_frames,
        "future_frames": future_frames,
        "stride": stride,
        "neighbor_top_k": neighbor_top_k,
        "min_overlap_frames": min_overlap_frames,
        "out_path": os.path.abspath(out_path),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Waymo multi-agent interaction samples for CounterPhys forecasting.")
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--history_frames", type=int, default=20)
    parser.add_argument("--future_frames", type=int, default=30)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--neighbor_top_k", type=int, default=8)
    parser.add_argument("--min_overlap_frames", type=int, default=20)
    args = parser.parse_args()

    summary = export_scene(
        scene_dir=args.scene_dir,
        history_frames=args.history_frames,
        future_frames=args.future_frames,
        stride=args.stride,
        neighbor_top_k=args.neighbor_top_k,
        min_overlap_frames=args.min_overlap_frames,
        out_path=args.out_json,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
