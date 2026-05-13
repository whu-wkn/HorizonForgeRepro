import json
import math
import random
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def _load_samples_json(path: str) -> list[dict]:
    path_obj = Path(path)
    if path_obj.suffix == ".jsonl":
        rows: list[dict] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        return list(raw["samples"])
    if isinstance(raw, list):
        return raw
    raise ValueError(f"unsupported sample json format: {path}")


def load_counterphys_samples(paths: Iterable[str]) -> list[dict]:
    merged: list[dict] = []
    for path in paths:
        merged.extend(_load_samples_json(path))
    return merged


def _yaw_deg_to_rot(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def world_to_local(points_world: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    return (points_world - ref_translation[None, :]) @ rot


def local_to_world(points_local: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    return points_local @ rot.T + ref_translation[None, :]


def compute_heading_deg_from_positions(
    positions_xyz: np.ndarray,
    fallback_yaw_deg: float = 0.0,
) -> np.ndarray:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float32)
    yaw_deg = np.full((positions_xyz.shape[0],), float(fallback_yaw_deg), dtype=np.float32)
    if positions_xyz.shape[0] < 2:
        return yaw_deg
    diffs = np.zeros((positions_xyz.shape[0], 2), dtype=np.float32)
    diffs[0] = positions_xyz[1, :2] - positions_xyz[0, :2]
    diffs[1:] = positions_xyz[1:, :2] - positions_xyz[:-1, :2]
    for i, (dx, dy) in enumerate(diffs):
        if abs(float(dx)) + abs(float(dy)) > 1e-6:
            yaw_deg[i] = math.degrees(math.atan2(float(dy), float(dx)))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


def compute_cv_rollout(history_xy: np.ndarray, future_len: int) -> np.ndarray:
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


def compute_xy_features(positions_xy: np.ndarray, yaw_deg: np.ndarray) -> np.ndarray:
    positions_xy = np.asarray(positions_xy, dtype=np.float32)
    yaw_deg = np.asarray(yaw_deg, dtype=np.float32)
    n = positions_xy.shape[0]
    feats = np.zeros((n, 6), dtype=np.float32)
    feats[:, 0:2] = positions_xy
    vel_xy = np.zeros((n, 2), dtype=np.float32)
    if n > 1:
        vel_xy[1:] = positions_xy[1:] - positions_xy[:-1]
        vel_xy[0] = vel_xy[1]
    feats[:, 2:4] = vel_xy
    yaw_rad = np.deg2rad(yaw_deg).astype(np.float32)
    feats[:, 4] = np.sin(yaw_rad)
    feats[:, 5] = np.cos(yaw_rad)
    return feats


def _sample_key(sample: dict) -> str:
    if "scenario_id" in sample and "intervention" in sample:
        return (
            f"{sample['scenario_id']}_"
            f"{sample['target']['object_id']}_"
            f"{sample['current_step']}_"
            f"{sample['intervention']['name']}"
        )
    return f"{sample['scene_id']}_{sample['target_instance_id']}_{sample['center_frame']}"


def _split_group_key(sample: dict) -> str:
    if "scenario_id" in sample and "intervention" in sample:
        return (
            f"{sample['scenario_id']}_"
            f"{sample['target']['object_id']}_"
            f"{sample['current_step']}"
        )
    return f"{sample['scene_id']}_{sample['target_instance_id']}_{sample['center_frame']}"


class CounterPhysJointSceneDataset(Dataset):
    def __init__(
        self,
        samples_jsons: list[str],
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        max_neighbors: int = 8,
        max_samples: Optional[int] = None,
    ) -> None:
        raw_samples = load_counterphys_samples(samples_jsons)
        examples = []
        for sample in raw_samples:
            if "scenario_id" in sample and "intervention" in sample:
                history_frames = int(sample["history_steps"])
                future_frames = int(sample["future_steps"])
                target_future_xy = np.asarray(
                    sample["intervention"]["dense_target_future_local_xyz"],
                    dtype=np.float32,
                )[:, :2]
                target_future_yaw = np.asarray(
                    sample["intervention"]["dense_target_future_local_yaw_deg"],
                    dtype=np.float32,
                )
                neighbors = []
                for candidate in sample.get("candidate_agents", []):
                    history_local_xyz = np.asarray(candidate.get("history_local_xyz", []), dtype=np.float32)
                    future_local_xyz = np.asarray(
                        candidate.get("pseudo_gt_future_local_xyz", candidate.get("future_local_xyz", [])),
                        dtype=np.float32,
                    )
                    history_yaw_deg = np.asarray(candidate.get("history_local_yaw_deg", []), dtype=np.float32)
                    if (
                        history_local_xyz.shape[0] != history_frames
                        or future_local_xyz.shape[0] != future_frames
                        or history_yaw_deg.shape[0] != history_frames
                    ):
                        continue
                    neighbors.append(
                        {
                            "instance_id": str(candidate.get("object_id", candidate.get("agent_index", ""))),
                            "history_xy": history_local_xyz[:, :2],
                            "future_xy": future_local_xyz[:, :2],
                            "history_yaw_deg": history_yaw_deg,
                            "pseudo_affected": bool(candidate.get("pseudo_affected", False)),
                            "pseudo_gt_source": str(candidate.get("pseudo_gt_source", "logged")),
                        }
                    )
                if not neighbors:
                    continue
                neighbors.sort(key=lambda n: float(np.linalg.norm(n["history_xy"][-1])))
                neighbors = neighbors[:max_neighbors]
                examples.append(
                    {
                        "sample_key": _sample_key(sample),
                        "split_group_key": _split_group_key(sample),
                        "scene_id": str(sample["scenario_id"]),
                        "target_instance_id": str(sample["target"]["object_id"]),
                        "center_frame": int(sample["current_step"]),
                        "history_frames": history_frames,
                        "future_frames": future_frames,
                        "target_future_xy": target_future_xy,
                        "target_future_yaw_deg": target_future_yaw,
                        "neighbors": neighbors,
                    }
                )
                continue

            history_frames = int(sample["history_frames"])
            future_frames = int(sample["future_frames"])
            target_states = sample["target"]["states"]
            target_local_xyz = np.asarray(target_states["positions_local_xyz"], dtype=np.float32)
            target_yaw_world = np.asarray(target_states["yaw_deg"], dtype=np.float32)
            if target_local_xyz.shape[0] < history_frames + future_frames:
                continue
            ref_yaw_deg = float(target_yaw_world[history_frames - 1])
            target_future_xy = target_local_xyz[history_frames : history_frames + future_frames, :2]
            target_future_yaw = target_yaw_world[history_frames : history_frames + future_frames] - ref_yaw_deg

            neighbors = []
            for neighbor in sample.get("neighbors", []):
                neighbor_states = neighbor["states"]
                nbr_local_xyz = np.asarray(neighbor_states["positions_local_xyz"], dtype=np.float32)
                nbr_yaw_world = np.asarray(neighbor_states["yaw_deg"], dtype=np.float32)
                if nbr_local_xyz.shape[0] < history_frames + future_frames:
                    continue
                nbr_hist_xy = nbr_local_xyz[:history_frames, :2]
                nbr_fut_xy = nbr_local_xyz[history_frames : history_frames + future_frames, :2]
                nbr_hist_yaw = nbr_yaw_world[:history_frames] - ref_yaw_deg
                neighbors.append(
                    {
                        "instance_id": str(neighbor["instance_id"]),
                        "history_xy": nbr_hist_xy,
                        "future_xy": nbr_fut_xy,
                        "history_yaw_deg": nbr_hist_yaw,
                    }
                )
            if not neighbors:
                continue

            neighbors.sort(key=lambda n: float(np.linalg.norm(n["history_xy"][-1])))
            neighbors = neighbors[:max_neighbors]
            examples.append(
                {
                    "sample_key": _sample_key(sample),
                    "split_group_key": _split_group_key(sample),
                    "scene_id": str(sample["scene_id"]),
                    "target_instance_id": str(sample["target_instance_id"]),
                    "center_frame": int(sample["center_frame"]),
                    "history_frames": history_frames,
                    "future_frames": future_frames,
                    "target_future_xy": target_future_xy,
                    "target_future_yaw_deg": target_future_yaw,
                    "neighbors": neighbors,
                }
            )

        group_to_indices: dict[str, list[int]] = {}
        for idx, ex in enumerate(examples):
            group_to_indices.setdefault(str(ex["split_group_key"]), []).append(idx)

        group_keys = list(group_to_indices.keys())
        rng = random.Random(seed)
        rng.shuffle(group_keys)
        val_group_count = max(1, int(len(group_keys) * val_ratio)) if len(group_keys) > 1 else 0
        if split == "train":
            chosen_groups = group_keys[val_group_count:] if val_group_count < len(group_keys) else group_keys
        elif split == "val":
            chosen_groups = group_keys[:val_group_count] if val_group_count > 0 else group_keys
        elif split == "all":
            chosen_groups = group_keys
        else:
            raise ValueError(f"unknown split: {split}")

        chosen: list[int] = []
        for group_key in chosen_groups:
            chosen.extend(group_to_indices[group_key])
        if max_samples is not None:
            chosen = chosen[:max_samples]

        self.examples = [examples[i] for i in chosen]
        self.max_neighbors = max_neighbors

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        history_frames = int(ex["history_frames"])
        future_frames = int(ex["future_frames"])
        target_future_feats = compute_xy_features(ex["target_future_xy"], ex["target_future_yaw_deg"])

        neighbor_history_feats = np.zeros((self.max_neighbors, history_frames, 6), dtype=np.float32)
        neighbor_future_xy = np.zeros((self.max_neighbors, future_frames, 2), dtype=np.float32)
        neighbor_cv_future_xy = np.zeros((self.max_neighbors, future_frames, 2), dtype=np.float32)
        neighbor_mask = np.zeros((self.max_neighbors,), dtype=bool)
        neighbor_ids = [""] * self.max_neighbors
        neighbor_affected_mask = np.zeros((self.max_neighbors,), dtype=bool)
        neighbor_changed_mask = np.zeros((self.max_neighbors,), dtype=bool)
        neighbor_pseudo_gt_source = [""] * self.max_neighbors

        for slot, neighbor in enumerate(ex["neighbors"][: self.max_neighbors]):
            neighbor_history_feats[slot] = compute_xy_features(neighbor["history_xy"], neighbor["history_yaw_deg"])
            neighbor_future_xy[slot] = neighbor["future_xy"]
            neighbor_cv_future_xy[slot] = compute_cv_rollout(neighbor["history_xy"], future_len=future_frames)
            neighbor_mask[slot] = True
            neighbor_ids[slot] = neighbor["instance_id"]
            neighbor_affected_mask[slot] = bool(neighbor.get("pseudo_affected", False))
            source = str(neighbor.get("pseudo_gt_source", ""))
            neighbor_pseudo_gt_source[slot] = source
            neighbor_changed_mask[slot] = source != "" and source != "logged"

        return {
            "sample_key": ex["sample_key"],
            "scene_id": ex["scene_id"],
            "target_instance_id": ex["target_instance_id"],
            "center_frame": np.int64(ex["center_frame"]),
            "target_future_xy": ex["target_future_xy"].astype(np.float32),
            "target_future_feats": target_future_feats,
            "neighbor_history_feats": neighbor_history_feats,
            "neighbor_future_xy": neighbor_future_xy,
            "neighbor_cv_future_xy": neighbor_cv_future_xy,
            "neighbor_mask": neighbor_mask,
            "neighbor_ids": neighbor_ids,
            "neighbor_affected_mask": neighbor_affected_mask,
            "neighbor_changed_mask": neighbor_changed_mask,
            "neighbor_pseudo_gt_source": neighbor_pseudo_gt_source,
        }

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        out = {}
        for key in batch[0].keys():
            vals = [row[key] for row in batch]
            first = vals[0]
            if isinstance(first, np.ndarray) and first.dtype != object:
                out[key] = torch.from_numpy(np.stack(vals, axis=0))
            elif isinstance(first, np.generic):
                out[key] = torch.from_numpy(np.asarray(vals))
            else:
                out[key] = vals
        return out


class GRUEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return h[-1]


class CounterPhysJointSceneModel(nn.Module):
    def __init__(
        self,
        history_frames: int,
        future_frames: int,
        feature_dim: int = 6,
        hidden_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.history_frames = history_frames
        self.future_frames = future_frames
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        self.control_encoder = GRUEncoder(feature_dim, hidden_dim)
        self.agent_encoder = GRUEncoder(feature_dim, hidden_dim)
        self.control_step_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.scene_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        decoder_in_dim = hidden_dim * 3 + 4
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        target_future_feats: torch.Tensor,
        target_future_xy: torch.Tensor,
        neighbor_history_feats: torch.Tensor,
        neighbor_cv_future_xy: torch.Tensor,
        neighbor_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_neighbors = neighbor_history_feats.shape[:2]
        control_global = self.control_encoder(target_future_feats)
        control_steps = self.control_step_proj(target_future_feats)

        flat_hist = neighbor_history_feats.view(batch_size * num_neighbors, self.history_frames, self.feature_dim)
        agent_tokens = self.agent_encoder(flat_hist).view(batch_size, num_neighbors, self.hidden_dim)
        agent_tokens = agent_tokens + control_global[:, None, :]

        encoded = self.scene_encoder(agent_tokens, src_key_padding_mask=~neighbor_mask.bool())
        denom = neighbor_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        scene_global = (encoded * neighbor_mask.float()[:, :, None]).sum(dim=1) / denom

        control_steps = control_steps[:, None, :, :].expand(-1, num_neighbors, -1, -1)
        agent_ctx = encoded[:, :, None, :].expand(-1, -1, self.future_frames, -1)
        scene_ctx = scene_global[:, None, None, :].expand(-1, num_neighbors, self.future_frames, -1)
        cv_ctx = neighbor_cv_future_xy
        tgt_ctx = target_future_xy[:, None, :, :].expand(-1, num_neighbors, -1, -1)
        decoder_in = torch.cat([agent_ctx, scene_ctx, control_steps, cv_ctx, tgt_ctx], dim=-1)
        residual = self.decoder(decoder_in)
        pred = neighbor_cv_future_xy + residual
        return torch.where(neighbor_mask[:, :, None, None], pred, torch.zeros_like(pred))


def compute_joint_scene_metrics(
    pred_xy: torch.Tensor,
    gt_xy: torch.Tensor,
    cv_xy: torch.Tensor,
    neighbor_mask: torch.Tensor,
) -> dict:
    mask = neighbor_mask.bool()
    if not torch.any(mask):
        return {
            "ADE": float("nan"),
            "FDE": float("nan"),
            "CV_ADE": float("nan"),
            "CV_FDE": float("nan"),
        }

    def _masked_scores(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = torch.norm(a - b, dim=-1)
        ade = diff.mean(dim=-1)
        fde = diff[:, :, -1]
        return ade[mask], fde[mask]

    ade, fde = _masked_scores(pred_xy, gt_xy)
    cv_ade, cv_fde = _masked_scores(cv_xy, gt_xy)
    return {
        "ADE": float(ade.mean().item()),
        "FDE": float(fde.mean().item()),
        "CV_ADE": float(cv_ade.mean().item()),
        "CV_FDE": float(cv_fde.mean().item()),
    }


def export_scene_prediction_rows(
    batch: dict,
    pred_xy: torch.Tensor,
) -> list[dict]:
    pred_np = pred_xy.detach().cpu().numpy()
    gt_np = batch["neighbor_future_xy"].detach().cpu().numpy()
    mask_np = batch["neighbor_mask"].detach().cpu().numpy().astype(bool)
    cv_np = batch["neighbor_cv_future_xy"].detach().cpu().numpy()
    target_np = batch["target_future_xy"].detach().cpu().numpy()
    rows = []
    for i in range(pred_np.shape[0]):
        rows.append(
            {
                "sample_key": batch["sample_key"][i],
                "scene_id": batch["scene_id"][i],
                "target_instance_id": batch["target_instance_id"][i],
                "center_frame": int(batch["center_frame"][i]),
                "target_future_xy": target_np[i].tolist(),
                "neighbor_ids": batch["neighbor_ids"][i],
                "neighbor_mask": mask_np[i].tolist(),
                "neighbor_affected_mask": batch.get("neighbor_affected_mask", [])[i].detach().cpu().numpy().astype(bool).tolist()
                if "neighbor_affected_mask" in batch
                else [],
                "neighbor_changed_mask": batch.get("neighbor_changed_mask", [])[i].detach().cpu().numpy().astype(bool).tolist()
                if "neighbor_changed_mask" in batch
                else [],
                "neighbor_pseudo_gt_source": batch.get("neighbor_pseudo_gt_source", [])[i]
                if "neighbor_pseudo_gt_source" in batch
                else [],
                "predicted_neighbor_future_xy": pred_np[i].tolist(),
                "gt_neighbor_future_xy": gt_np[i].tolist(),
                "cv_neighbor_future_xy": cv_np[i].tolist(),
            }
        )
    return rows


def ckpt_payload(model: CounterPhysJointSceneModel, **extra: object) -> dict:
    payload = {
        "state_dict": model.state_dict(),
        "history_frames": model.history_frames,
        "future_frames": model.future_frames,
        "feature_dim": model.feature_dim,
        "hidden_dim": model.hidden_dim,
    }
    payload.update(extra)
    return payload
