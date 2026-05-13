import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _add_unitraj_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    unitraj_dir = repo_root / "third_party" / "UniTraj"
    if unitraj_dir.is_dir():
        unitraj_str = str(unitraj_dir)
        if unitraj_str not in sys.path:
            sys.path.insert(0, unitraj_str)


_add_unitraj_to_path()

from unitraj.models.wayformer.wayformer import Wayformer  # noqa: E402


AGENT_FEAT_DIM = 39
MAP_FEAT_DIM = 29


def _yaw_deg_to_rot(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _world_to_local(points_world: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    return (points_world - ref_translation[None, :]) @ rot


def _compute_vel_xy(positions_xy: np.ndarray) -> np.ndarray:
    positions_xy = np.asarray(positions_xy, dtype=np.float32)
    vel = np.zeros_like(positions_xy, dtype=np.float32)
    if positions_xy.shape[0] > 1:
        vel[1:] = positions_xy[1:] - positions_xy[:-1]
        vel[0] = vel[1]
    return vel


def _agent_features(
    positions_local_xyz: np.ndarray,
    yaw_local_deg: np.ndarray,
    box_size_xyz: np.ndarray,
) -> np.ndarray:
    positions_local_xyz = np.asarray(positions_local_xyz, dtype=np.float32)
    yaw_local_deg = np.asarray(yaw_local_deg, dtype=np.float32)
    box_size_xyz = np.asarray(box_size_xyz, dtype=np.float32)
    n = positions_local_xyz.shape[0]
    feats = np.zeros((n, AGENT_FEAT_DIM), dtype=np.float32)
    feats[:, 0:3] = positions_local_xyz[:, :3]
    feats[:, 3:6] = box_size_xyz[:, :3]
    yaw_rad = np.deg2rad(yaw_local_deg).astype(np.float32)
    vel_xy = _compute_vel_xy(positions_local_xyz[:, :2])
    feats[:, 6] = yaw_rad
    feats[:, 7:9] = vel_xy
    feats[:, 9] = np.sin(yaw_rad)
    feats[:, 10] = np.cos(yaw_rad)
    return feats


def _build_map_polyline_from_future(future_local_xyz: np.ndarray, num_points: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(future_local_xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        poly = np.zeros((1, num_points, MAP_FEAT_DIM), dtype=np.float32)
        mask = np.zeros((1, num_points), dtype=bool)
        return poly, mask
    idx = np.linspace(0, pts.shape[0] - 1, num_points)
    lo = np.floor(idx).astype(np.int64)
    hi = np.ceil(idx).astype(np.int64)
    alpha = (idx - lo).astype(np.float32)[:, None]
    interp = (1.0 - alpha) * pts[lo] + alpha * pts[hi]
    dirs = np.zeros_like(interp)
    if interp.shape[0] > 1:
        dirs[:-1] = interp[1:] - interp[:-1]
        dirs[-1] = dirs[-2]
    poly = np.zeros((1, num_points, MAP_FEAT_DIM), dtype=np.float32)
    poly[0, :, 0:3] = interp[:, :3]
    poly[0, :, 3:6] = dirs[:, :3]
    poly[0, :, 6] = 1.0
    mask = np.ones((1, num_points), dtype=bool)
    return poly, mask


def _class_to_type_id(name: str) -> int:
    name = str(name).lower()
    if "vehicle" in name or "car" in name:
        return 1
    if "ped" in name:
        return 2
    if "cycl" in name or "bike" in name:
        return 3
    return 0


class CounterPhysWayformerOfficialDataset(Dataset):
    def __init__(
        self,
        samples_json: str,
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        max_agents: int = 16,
        map_points: int = 20,
        max_samples: Optional[int] = None,
    ) -> None:
        with open(samples_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw

        examples: List[dict] = []
        for sample in samples:
            history_frames = int(sample["history_frames"])
            future_frames = int(sample["future_frames"])
            target = sample["target"]
            target_world = np.asarray(target["states"]["positions_world_xyz"], dtype=np.float32)
            target_yaw = np.asarray(target["states"]["yaw_deg"], dtype=np.float32)
            target_box = np.asarray(target["box_size_xyz"], dtype=np.float32)

            for neighbor in sample["neighbors"]:
                nbr_world = np.asarray(neighbor["states"]["positions_world_xyz"], dtype=np.float32)
                nbr_yaw = np.asarray(neighbor["states"]["yaw_deg"], dtype=np.float32)
                nbr_box = np.asarray(neighbor["box_size_xyz"], dtype=np.float32)
                if nbr_world.shape[0] < history_frames + future_frames:
                    continue

                ref_translation = nbr_world[history_frames - 1].copy()
                ref_yaw_deg = float(nbr_yaw[history_frames - 1])

                center_hist_world = nbr_world[:history_frames]
                center_fut_world = nbr_world[history_frames : history_frames + future_frames]
                center_hist_local = _world_to_local(center_hist_world, ref_translation, ref_yaw_deg)
                center_fut_local = _world_to_local(center_fut_world, ref_translation, ref_yaw_deg)
                center_yaw_local = nbr_yaw[:history_frames] - ref_yaw_deg

                target_hist_local = _world_to_local(target_world[:history_frames], ref_translation, ref_yaw_deg)
                target_yaw_local = target_yaw[:history_frames] - ref_yaw_deg
                target_fut_world = target_world[history_frames : history_frames + future_frames]
                target_fut_local = _world_to_local(target_fut_world, ref_translation, ref_yaw_deg)
                target_future_yaw_local = target_yaw[history_frames : history_frames + future_frames] - ref_yaw_deg

                others = []
                responder_last = center_hist_world[-1, :2]
                for other in sample["neighbors"]:
                    if str(other["instance_id"]) == str(neighbor["instance_id"]):
                        continue
                    other_world = np.asarray(other["states"]["positions_world_xyz"], dtype=np.float32)
                    if other_world.shape[0] < history_frames:
                        continue
                    dist = float(np.linalg.norm(other_world[history_frames - 1, :2] - responder_last))
                    others.append((dist, other))
                others.sort(key=lambda x: x[0])

                examples.append(
                    {
                        "scenario_id": f"{sample['scene_id']}_t{sample['target_instance_id']}_r{neighbor['instance_id']}_f{sample['center_frame']}",
                        "scene_id": str(sample["scene_id"]),
                        "target_instance_id": str(sample["target_instance_id"]),
                        "response_instance_id": str(neighbor["instance_id"]),
                        "history_frames": history_frames,
                        "future_frames": future_frames,
                        "ref_translation": ref_translation,
                        "ref_yaw_deg": ref_yaw_deg,
                        "center_hist_local": center_hist_local,
                        "center_fut_local": center_fut_local,
                        "center_hist_yaw_local": center_yaw_local,
                        "center_box": nbr_box[:history_frames],
                        "center_class_name": neighbor.get("class_name", "Vehicle"),
                        "target_hist_local": target_hist_local,
                        "target_hist_yaw_local": target_yaw_local,
                        "target_box": target_box[:history_frames],
                        "target_future_local": target_fut_local,
                        "target_future_yaw_local": target_future_yaw_local,
                        "target_future_box": target_box[history_frames : history_frames + future_frames],
                        "context_neighbors": [item[1] for item in others[: max_agents - 2]],
                    }
                )

        indices = list(range(len(examples)))
        rng = random.Random(seed)
        rng.shuffle(indices)
        val_count = max(1, int(len(indices) * val_ratio)) if len(indices) > 1 else 0
        if split == "train":
            chosen = indices[val_count:] if val_count < len(indices) else indices
        elif split == "val":
            chosen = indices[:val_count] if val_count > 0 else indices
        else:
            raise ValueError(f"unknown split: {split}")
        if max_samples is not None:
            chosen = chosen[:max_samples]

        self.examples = [examples[i] for i in chosen]
        self.max_agents = max_agents
        self.map_points = map_points

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        history_frames = int(ex["history_frames"])
        future_frames = int(ex["future_frames"])

        obj_trajs = np.zeros((self.max_agents, history_frames, AGENT_FEAT_DIM), dtype=np.float32)
        obj_mask = np.zeros((self.max_agents, history_frames), dtype=bool)

        obj_trajs[0] = _agent_features(
            ex["center_hist_local"],
            ex["center_hist_yaw_local"],
            ex["center_box"],
        )
        obj_mask[0] = True

        target_cond_local = ex["target_future_local"]
        target_cond_yaw = ex["target_future_yaw_local"]
        target_cond_box = ex["target_future_box"]
        if target_cond_local.shape[0] < history_frames:
            pad = history_frames - target_cond_local.shape[0]
            target_cond_local = np.pad(target_cond_local, ((0, pad), (0, 0)), mode="edge")
            target_cond_yaw = np.pad(target_cond_yaw, (0, pad), mode="edge")
            target_cond_box = np.pad(target_cond_box, ((0, pad), (0, 0)), mode="edge")
        else:
            target_cond_local = target_cond_local[:history_frames]
            target_cond_yaw = target_cond_yaw[:history_frames]
            target_cond_box = target_cond_box[:history_frames]

        obj_trajs[1] = _agent_features(
            target_cond_local,
            target_cond_yaw,
            target_cond_box,
        )
        obj_mask[1] = True

        context_ids: List[str] = [str(ex["target_instance_id"])]
        for slot, neighbor in enumerate(ex["context_neighbors"][: self.max_agents - 2], start=2):
            other_world = np.asarray(neighbor["states"]["positions_world_xyz"], dtype=np.float32)[:history_frames]
            other_yaw = np.asarray(neighbor["states"]["yaw_deg"], dtype=np.float32)[:history_frames]
            other_box = np.asarray(neighbor["box_size_xyz"], dtype=np.float32)[:history_frames]
            other_local = _world_to_local(other_world, ex["ref_translation"], ex["ref_yaw_deg"])
            other_yaw_local = other_yaw - ex["ref_yaw_deg"]
            obj_trajs[slot] = _agent_features(other_local, other_yaw_local, other_box)
            obj_mask[slot] = True
            context_ids.append(str(neighbor["instance_id"]))

        map_polylines, map_mask = _build_map_polyline_from_future(
            ex["target_future_local"], num_points=self.map_points
        )
        center_gt = ex["center_fut_local"][:, :2].astype(np.float32)
        center_gt_mask = np.ones((future_frames,), dtype=bool)

        record = {
            "scenario_id": ex["scenario_id"],
            "obj_trajs": obj_trajs,
            "obj_trajs_mask": obj_mask,
            "track_index_to_predict": np.int64(0),
            "map_polylines": map_polylines,
            "map_polylines_mask": map_mask,
            "center_gt_trajs": center_gt,
            "center_gt_trajs_mask": center_gt_mask,
            "center_gt_final_valid_idx": np.int64(future_frames - 1),
            "center_objects_id": ex["response_instance_id"],
            "center_objects_type": np.int64(_class_to_type_id(ex["center_class_name"])),
            "center_objects_world": np.zeros((7,), dtype=np.float32),
            "center_gt_trajs_src": np.concatenate(
                [ex["center_hist_local"][:, :2], ex["center_fut_local"][:, :2]], axis=0
            ).astype(np.float32),
            "dataset_name": "counterphys",
            "map_center": np.zeros((3,), dtype=np.float32),
            "scene_id": ex["scene_id"],
            "target_instance_id": ex["target_instance_id"],
            "response_instance_id": ex["response_instance_id"],
            "context_neighbor_ids": np.asarray(context_ids, dtype=object),
        }
        return record

    @staticmethod
    def collate_fn(data_list: List[dict]) -> dict:
        batch_size = len(data_list)
        keys = data_list[0].keys()
        input_dict: Dict[str, object] = {}
        for key in keys:
            values = [item[key] for item in data_list]
            first = values[0]
            if isinstance(first, np.ndarray) and first.dtype != object:
                input_dict[key] = torch.from_numpy(np.stack(values, axis=0))
            elif isinstance(first, np.generic):
                input_dict[key] = torch.from_numpy(np.asarray(values))
            elif isinstance(first, (int, float, bool)):
                input_dict[key] = torch.from_numpy(np.asarray(values))
            else:
                input_dict[key] = values
        if isinstance(input_dict.get("center_objects_type"), torch.Tensor):
            input_dict["center_objects_type"] = input_dict["center_objects_type"].numpy()
        return {"batch_size": batch_size, "input_dict": input_dict, "batch_sample_count": batch_size}


def build_counterphys_wayformer_config(
    past_len: int,
    future_len: int,
    max_num_agents: int,
    max_num_roads: int = 1,
    max_points_per_lane: int = 20,
) -> dict:
    return {
        "model_name": "wayformer",
        "use_map_image": False,
        "use_map_lanes": True,
        "num_modes": 6,
        "num_agent_feature": AGENT_FEAT_DIM,
        "num_map_feature": MAP_FEAT_DIM,
        "hidden_size": 256,
        "num_encoder_layers": 2,
        "num_decoder_layers": 4,
        "tx_hidden_size": 512,
        "tx_num_heads": 4,
        "dropout": 0.1,
        "entropy_weight": 40.0,
        "kl_weight": 20.0,
        "use_FDEADE_aux_loss": True,
        "num_queries_dec": 32,
        "num_queries_enc": 96,
        "max_epochs": 20,
        "learning_rate": 1e-4,
        "learning_rate_sched": [10, 15],
        "optimizer": "AdamW",
        "scheduler": "multistep",
        "grad_clip_norm": 5,
        "train_batch_size": 64,
        "eval_batch_size": 128,
        "max_num_agents": max_num_agents,
        "map_range": 100,
        "max_num_roads": max_num_roads,
        "manually_split_lane": False,
        "point_sampled_interval": 1,
        "num_points_each_polyline": max_points_per_lane,
        "vector_break_dist_thresh": 1.0,
        "max_points_per_lane": max_points_per_lane,
        "past_len": past_len,
        "future_len": future_len,
        "eval_waymo": False,
        "eval_nuscenes": False,
        "eval_argoverse2": False,
    }
