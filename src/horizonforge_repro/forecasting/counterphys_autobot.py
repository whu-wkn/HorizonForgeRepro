import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def _resample_polyline(points_xy: np.ndarray, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    if points_xy.shape[0] == 0:
        return np.zeros((num_points, 2), dtype=np.float32), np.zeros((num_points,), dtype=bool)
    if points_xy.shape[0] == 1:
        out = np.repeat(points_xy.astype(np.float32), num_points, axis=0)
        mask = np.zeros((num_points,), dtype=bool)
        mask[0] = True
        return out, mask
    idx = np.linspace(0, points_xy.shape[0] - 1, num_points)
    lo = np.floor(idx).astype(np.int64)
    hi = np.ceil(idx).astype(np.int64)
    alpha = (idx - lo).astype(np.float32)[:, None]
    out = (1.0 - alpha) * points_xy[lo] + alpha * points_xy[hi]
    return out.astype(np.float32), np.ones((num_points,), dtype=bool)


def _compute_final_valid_idx(mask: np.ndarray) -> int:
    valid = np.where(mask > 0)[0]
    if len(valid) == 0:
        return 0
    return int(valid[-1])


def _centerline_from_sample(sample: dict, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    full = np.asarray(sample["target"]["states"]["positions_local_xyz"], dtype=np.float32)[:, :2]
    return _resample_polyline(full, num_points=num_points)


def _build_agent_tensor(positions_xy: np.ndarray, history_frames: int, future_frames: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    positions_xy = np.asarray(positions_xy, dtype=np.float32)[..., :2]
    total = history_frames + future_frames
    assert positions_xy.shape[0] >= total, f"expected >= {total} steps, got {positions_xy.shape[0]}"
    hist = positions_xy[:history_frames]
    fut = positions_xy[history_frames:history_frames + future_frames]
    hist_mask = np.ones((history_frames,), dtype=bool)
    fut_mask = np.ones((future_frames,), dtype=bool)
    return hist, hist_mask, fut, fut_mask


@dataclass
class CounterPhysSampleMeta:
    scene_id: str
    target_instance_id: str
    center_frame: int


class CounterPhysAutoBotDataset(Dataset):
    def __init__(
        self,
        samples_json: str,
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        max_agents: int = 9,
        map_points: int = 20,
        max_samples: Optional[int] = None,
    ) -> None:
        self.samples_json = samples_json
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        self.max_agents = max_agents
        self.map_points = map_points

        with open(samples_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self._all_samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
        indices = list(range(len(self._all_samples)))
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
        self.indices = chosen

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        sample = self._all_samples[self.indices[idx]]
        history_frames = int(sample["history_frames"])
        future_frames = int(sample["future_frames"])

        target_hist, target_hist_mask, target_fut, target_fut_mask = _build_agent_tensor(
            sample["target"]["states"]["positions_local_xyz"],
            history_frames=history_frames,
            future_frames=future_frames,
        )

        obj_trajs = np.zeros((self.max_agents, history_frames, 2), dtype=np.float32)
        obj_trajs_mask = np.zeros((self.max_agents, history_frames), dtype=bool)
        obj_trajs[0] = target_hist
        obj_trajs_mask[0] = target_hist_mask

        neighbor_ids: List[str] = []
        for slot, neighbor in enumerate(sample["neighbors"][: self.max_agents - 1], start=1):
            hist, hist_mask, _fut, _fut_mask = _build_agent_tensor(
                neighbor["states"]["positions_local_xyz"],
                history_frames=history_frames,
                future_frames=future_frames,
            )
            obj_trajs[slot] = hist
            obj_trajs_mask[slot] = hist_mask
            neighbor_ids.append(str(neighbor["instance_id"]))

        map_polyline, map_mask = _centerline_from_sample(sample, num_points=self.map_points)
        map_polylines = map_polyline[None, :, :]
        map_polylines_mask = map_mask[None, :]

        scenario_id = f"{sample['scene_id']}_t{sample['target_instance_id']}_f{sample['center_frame']}"
        record = {
            "scenario_id": scenario_id,
            "obj_trajs": obj_trajs,
            "obj_trajs_mask": obj_trajs_mask,
            "track_index_to_predict": np.int64(0),
            "map_polylines": map_polylines,
            "map_polylines_mask": map_polylines_mask,
            "center_gt_trajs": target_fut.astype(np.float32),
            "center_gt_trajs_mask": target_fut_mask.astype(bool),
            "center_gt_final_valid_idx": np.int64(_compute_final_valid_idx(target_fut_mask)),
            "center_objects_id": str(sample["target_instance_id"]),
            "center_objects_type": np.int64(1),
            "center_objects_world": np.zeros((7,), dtype=np.float32),
            "center_gt_trajs_src": np.concatenate(
                [
                    np.asarray(sample["target"]["states"]["positions_local_xyz"], dtype=np.float32)[:, :2],
                    np.zeros((history_frames + future_frames, 8), dtype=np.float32),
                ],
                axis=-1,
            ),
            "dataset_name": "counterphys",
            "map_center": np.zeros((3,), dtype=np.float32),
            "meta_center_frame": np.int64(sample["center_frame"]),
            "meta_neighbor_ids": np.asarray(neighbor_ids, dtype=object),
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


def default_autobot_config(past_len: int, future_len: int) -> dict:
    return {
        "future_len": future_len,
        "past_len": past_len,
        "hidden_size": 128,
        "num_modes": 6,
        "num_encoder_layers": 2,
        "num_decoder_layers": 2,
        "tx_hidden_size": 384,
        "tx_num_heads": 16,
        "dropout": 0.1,
        "entropy_weight": 40.0,
        "kl_weight": 20.0,
        "use_FDEADE_aux_loss": True,
        "learning_rate": 7.5e-4,
        "learning_rate_sched": [10, 20, 30, 40, 50],
        "max_epochs": 10,
        "grad_clip_norm": 5.0,
        "eval_waymo": False,
        "eval_nuscenes": False,
        "eval_argoverse2": False,
    }
