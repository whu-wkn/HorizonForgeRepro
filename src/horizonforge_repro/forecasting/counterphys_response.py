import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def _compute_cv_rollout(history_xy: np.ndarray, future_len: int) -> np.ndarray:
    history_xy = np.asarray(history_xy, dtype=np.float32)
    if history_xy.shape[0] >= 2:
        vel = history_xy[-1] - history_xy[-2]
    else:
        vel = np.zeros((2,), dtype=np.float32)
    rollout = []
    cur = history_xy[-1].copy()
    for _ in range(future_len):
        cur = cur + vel
        rollout.append(cur.copy())
    return np.asarray(rollout, dtype=np.float32)


class CounterPhysResponseDataset(Dataset):
    def __init__(
        self,
        samples_json: str,
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        max_samples: Optional[int] = None,
    ) -> None:
        with open(samples_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
        examples = []
        for sample in samples:
            history_frames = int(sample["history_frames"])
            future_frames = int(sample["future_frames"])
            target_future = np.asarray(sample["target"]["states"]["positions_local_xyz"], dtype=np.float32)[
                history_frames : history_frames + future_frames, :2
            ]
            target_id = str(sample["target_instance_id"])
            scene_id = str(sample["scene_id"])
            center_frame = int(sample["center_frame"])
            for neighbor in sample["neighbors"]:
                neighbor_id = str(neighbor["instance_id"])
                nbr_states = np.asarray(neighbor["states"]["positions_local_xyz"], dtype=np.float32)
                nbr_hist = nbr_states[:history_frames, :2]
                nbr_future = nbr_states[history_frames : history_frames + future_frames, :2]
                examples.append(
                    {
                        "scenario_id": f"{scene_id}_t{target_id}_n{neighbor_id}_f{center_frame}",
                        "scene_id": scene_id,
                        "target_instance_id": target_id,
                        "neighbor_instance_id": neighbor_id,
                        "history_frames": history_frames,
                        "future_frames": future_frames,
                        "target_future_xy": target_future,
                        "neighbor_history_xy": nbr_hist,
                        "neighbor_future_xy": nbr_future,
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

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        nbr_hist = ex["neighbor_history_xy"].astype(np.float32)
        target_future = ex["target_future_xy"].astype(np.float32)
        nbr_future = ex["neighbor_future_xy"].astype(np.float32)
        cv_rollout = _compute_cv_rollout(nbr_hist, nbr_future.shape[0])
        residual = nbr_future - cv_rollout
        return {
            "scenario_id": ex["scenario_id"],
            "scene_id": ex["scene_id"],
            "target_instance_id": ex["target_instance_id"],
            "neighbor_instance_id": ex["neighbor_instance_id"],
            "neighbor_history_xy": nbr_hist,
            "target_future_xy": target_future,
            "neighbor_future_xy": nbr_future,
            "cv_future_xy": cv_rollout,
            "neighbor_future_residual_xy": residual,
        }

    @staticmethod
    def collate_fn(batch: List[dict]) -> dict:
        out: Dict[str, object] = {}
        for key in batch[0].keys():
            vals = [b[key] for b in batch]
            if isinstance(vals[0], np.ndarray):
                out[key] = torch.from_numpy(np.stack(vals, axis=0))
            else:
                out[key] = vals
        return out


class ResponseMLP(nn.Module):
    def __init__(self, history_frames: int, future_frames: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.history_frames = history_frames
        self.future_frames = future_frames
        in_dim = history_frames * 2 + future_frames * 2
        out_dim = future_frames * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, neighbor_history_xy: torch.Tensor, target_future_xy: torch.Tensor, cv_future_xy: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [
                neighbor_history_xy.reshape(neighbor_history_xy.shape[0], -1),
                target_future_xy.reshape(target_future_xy.shape[0], -1),
            ],
            dim=1,
        )
        residual = self.net(x).reshape(x.shape[0], self.future_frames, 2)
        return cv_future_xy + residual


@torch.no_grad()
def compute_response_metrics(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> dict:
    diff = torch.norm(pred_xy - gt_xy, dim=-1)
    ade = diff.mean(dim=-1)
    fde = diff[:, -1]
    return {
        "ADE": float(ade.mean().item()),
        "FDE": float(fde.mean().item()),
    }

