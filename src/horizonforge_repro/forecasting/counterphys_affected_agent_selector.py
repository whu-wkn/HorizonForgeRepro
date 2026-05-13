from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


WOMD_FPS = 10.0


def _wrap_angle_deg(angle_deg: np.ndarray | float) -> np.ndarray:
    return (np.asarray(angle_deg, dtype=np.float32) + 180.0) % 360.0 - 180.0


def _yaw_deg_to_rot(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.asarray([[c, -s], [s, c]], dtype=np.float32)


def world_to_local(points_world_xyz: np.ndarray, ref_translation_xyz: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    points_world_xyz = np.asarray(points_world_xyz, dtype=np.float32)
    ref_translation_xyz = np.asarray(ref_translation_xyz, dtype=np.float32)
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    out = np.zeros_like(points_world_xyz, dtype=np.float32)
    out[:, :2] = (points_world_xyz[:, :2] - ref_translation_xyz[None, :2]) @ rot
    out[:, 2] = points_world_xyz[:, 2] - float(ref_translation_xyz[2])
    return out


def compute_xy_features(positions_xy: np.ndarray, yaw_deg: np.ndarray, speed_mps: np.ndarray) -> np.ndarray:
    positions_xy = np.asarray(positions_xy, dtype=np.float32)
    yaw_deg = np.asarray(yaw_deg, dtype=np.float32)
    speed_mps = np.asarray(speed_mps, dtype=np.float32).reshape(-1)
    n = positions_xy.shape[0]
    feats = np.zeros((n, 7), dtype=np.float32)
    feats[:, 0:2] = positions_xy
    vel_xy = np.zeros((n, 2), dtype=np.float32)
    if n > 1:
        vel_xy[1:] = positions_xy[1:] - positions_xy[:-1]
        vel_xy[0] = vel_xy[1]
    feats[:, 2:4] = vel_xy
    yaw_rad = np.deg2rad(yaw_deg).astype(np.float32)
    feats[:, 4] = np.sin(yaw_rad)
    feats[:, 5] = np.cos(yaw_rad)
    feats[:, 6] = speed_mps
    return feats


def build_control_feats(
    logged_xy: np.ndarray,
    intervention_xy: np.ndarray,
    logged_yaw_deg: np.ndarray,
    intervention_yaw_deg: np.ndarray,
    logged_speed_mps: np.ndarray,
    intervention_speed_mps: np.ndarray,
) -> np.ndarray:
    logged_xy = np.asarray(logged_xy, dtype=np.float32)
    intervention_xy = np.asarray(intervention_xy, dtype=np.float32)
    logged_yaw_deg = np.asarray(logged_yaw_deg, dtype=np.float32)
    intervention_yaw_deg = np.asarray(intervention_yaw_deg, dtype=np.float32)
    logged_speed_mps = np.asarray(logged_speed_mps, dtype=np.float32).reshape(-1)
    intervention_speed_mps = np.asarray(intervention_speed_mps, dtype=np.float32).reshape(-1)
    delta_xy = intervention_xy - logged_xy
    delta_yaw_rad = np.deg2rad(_wrap_angle_deg(intervention_yaw_deg - logged_yaw_deg)).astype(np.float32)
    intervention_yaw_rad = np.deg2rad(intervention_yaw_deg).astype(np.float32)
    feats = np.concatenate(
        [
            intervention_xy,
            delta_xy,
            np.sin(intervention_yaw_rad)[:, None],
            np.cos(intervention_yaw_rad)[:, None],
            np.sin(delta_yaw_rad)[:, None],
            np.cos(delta_yaw_rad)[:, None],
            intervention_speed_mps[:, None],
            (intervention_speed_mps - logged_speed_mps)[:, None],
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def compute_cv_rollout(history_xy: np.ndarray, future_len: int) -> np.ndarray:
    history_xy = np.asarray(history_xy, dtype=np.float32)
    if history_xy.shape[0] >= 2:
        vel = history_xy[-1] - history_xy[-2]
    else:
        vel = np.zeros((2,), dtype=np.float32)
    rollout = []
    cur = history_xy[-1].copy()
    for _ in range(int(future_len)):
        cur = cur + vel
        rollout.append(cur.copy())
    return np.asarray(rollout, dtype=np.float32)


def min_same_time_distance(target_xy: np.ndarray, actor_xy: np.ndarray) -> float:
    target_xy = np.asarray(target_xy, dtype=np.float32)
    actor_xy = np.asarray(actor_xy, dtype=np.float32)
    return float(np.linalg.norm(target_xy - actor_xy, axis=1).min())


def heuristic_selector_logits(
    current_distance_m: torch.Tensor,
    cv_intervention_min_distance_m: torch.Tensor,
    cv_clearance_drop_m: torch.Tensor,
    *,
    distance_threshold_m: float = 20.0,
    risk_threshold_m: float = 9.0,
    clearance_drop_threshold_m: float = 1.0,
) -> torch.Tensor:
    score = torch.zeros_like(current_distance_m)
    score = score + (current_distance_m <= float(distance_threshold_m)).float()
    score = score + (cv_intervention_min_distance_m <= float(risk_threshold_m)).float()
    score = score + (cv_clearance_drop_m >= float(clearance_drop_threshold_m)).float()
    return score - 1.5


def _load_jsonl_records(paths: Iterable[str]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


class CounterPhysAffectedAgentDataset(Dataset):
    def __init__(
        self,
        jsonl_paths: list[str],
        *,
        intervention_names: Optional[list[str]] = None,
        max_examples: Optional[int] = None,
    ) -> None:
        self.records = _load_jsonl_records(jsonl_paths)
        allowed = set(intervention_names) if intervention_names else None
        self.index_rows: list[tuple[int, int]] = []
        positives = 0
        for record_idx, record in enumerate(self.records):
            if allowed is not None and record["intervention"]["name"] not in allowed:
                continue
            for cand_idx, candidate in enumerate(record.get("candidate_agents", [])):
                self.index_rows.append((record_idx, cand_idx))
                positives += int(bool(candidate["pseudo_affected"]))
        if max_examples is not None:
            self.index_rows = self.index_rows[: max(0, int(max_examples))]
            positives = sum(
                int(bool(self.records[record_idx]["candidate_agents"][cand_idx]["pseudo_affected"]))
                for record_idx, cand_idx in self.index_rows
            )
        self.num_positive = int(positives)
        self.num_total = int(len(self.index_rows))
        self._h5_cache: dict[str, h5py.File] = {}

    def __len__(self) -> int:
        return len(self.index_rows)

    def _get_h5(self, path: str) -> h5py.File:
        path = str(Path(path).resolve())
        hf = self._h5_cache.get(path)
        if hf is None:
            hf = h5py.File(path, "r")
            self._h5_cache[path] = hf
        return hf

    def __getitem__(self, idx: int) -> dict:
        record_idx, cand_idx = self.index_rows[idx]
        record = self.records[record_idx]
        candidate = record["candidate_agents"][cand_idx]

        hf = self._get_h5(record["h5_path"])
        ep = hf[str(record["episode_idx"])]
        current_step = int(record["current_step"])
        history_steps = int(record["history_steps"])
        future_steps = int(record["future_steps"])
        t0 = int(current_step - history_steps + 1)
        agent_idx = int(candidate["agent_index"])

        pos_world = np.asarray(ep["agent/pos"][agent_idx, t0 : current_step + 1], dtype=np.float32)
        yaw_world_deg = np.degrees(np.asarray(ep["agent/yaw_bbox"][agent_idx, t0 : current_step + 1], dtype=np.float32))
        yaw_world_deg = yaw_world_deg.reshape(-1).astype(np.float32)
        speed_mps = np.asarray(ep["agent/spd"][agent_idx, t0 : current_step + 1], dtype=np.float32).reshape(-1)

        ref_translation = np.asarray(record["target"]["ref_world_translation_xyz"], dtype=np.float32)
        ref_yaw_deg = float(record["target"]["ref_world_yaw_deg"])
        history_local_xyz = world_to_local(pos_world, ref_translation, ref_yaw_deg)
        history_local_yaw_deg = _wrap_angle_deg(yaw_world_deg - ref_yaw_deg).astype(np.float32)

        candidate_history_xy = history_local_xyz[:, :2].astype(np.float32)
        candidate_history_feats = compute_xy_features(candidate_history_xy, history_local_yaw_deg, speed_mps)

        logged_xy = np.asarray(record["target"]["logged_future_local_xyz"], dtype=np.float32)[:, :2]
        intervention_xy = np.asarray(record["intervention"]["dense_target_future_local_xyz"], dtype=np.float32)[:, :2]
        control_feats = build_control_feats(
            logged_xy=logged_xy,
            intervention_xy=intervention_xy,
            logged_yaw_deg=np.asarray(record["target"]["logged_future_local_yaw_deg"], dtype=np.float32),
            intervention_yaw_deg=np.asarray(record["intervention"]["dense_target_future_local_yaw_deg"], dtype=np.float32),
            logged_speed_mps=np.asarray(record["target"]["logged_future_speed_mps"], dtype=np.float32),
            intervention_speed_mps=np.asarray(record["intervention"]["dense_target_future_speed_mps"], dtype=np.float32),
        )

        candidate_cv_future_xy = compute_cv_rollout(candidate_history_xy, future_steps)
        cv_original_min_distance_m = min_same_time_distance(logged_xy, candidate_cv_future_xy)
        cv_intervention_min_distance_m = min_same_time_distance(intervention_xy, candidate_cv_future_xy)
        cv_clearance_drop_m = cv_original_min_distance_m - cv_intervention_min_distance_m
        current_rel_xy = candidate_history_xy[-1]
        current_distance_m = float(np.linalg.norm(current_rel_xy))

        scalar_feats = np.asarray(
            [
                current_rel_xy[0],
                current_rel_xy[1],
                current_distance_m,
                float(speed_mps[-1]),
                float(record["summary"]["target_plan_shift_final_m"]),
                float(record["summary"]["target_plan_shift_max_m"]),
                cv_original_min_distance_m,
                cv_intervention_min_distance_m,
                cv_clearance_drop_m,
            ],
            dtype=np.float32,
        )

        return {
            "scenario_id": str(record["scenario_id"]),
            "intervention_name": str(record["intervention"]["name"]),
            "target_object_id": np.int64(record["target"]["object_id"]),
            "candidate_object_id": np.int64(candidate["object_id"]),
            "control_feats": control_feats,
            "candidate_history_feats": candidate_history_feats,
            "scalar_feats": scalar_feats,
            "label": np.float32(bool(candidate["pseudo_affected"])),
            "current_distance_m": np.float32(current_distance_m),
            "cv_original_min_distance_m": np.float32(cv_original_min_distance_m),
            "cv_intervention_min_distance_m": np.float32(cv_intervention_min_distance_m),
            "cv_clearance_drop_m": np.float32(cv_clearance_drop_m),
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

    def close(self) -> None:
        for hf in self._h5_cache.values():
            try:
                hf.close()
            except Exception:
                pass
        self._h5_cache.clear()


class GRUEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return h[-1]


class CounterPhysAffectedAgentSelector(nn.Module):
    def __init__(
        self,
        control_dim: int = 10,
        history_dim: int = 7,
        scalar_dim: int = 9,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.control_encoder = GRUEncoder(control_dim, hidden_dim)
        self.history_encoder = GRUEncoder(history_dim, hidden_dim)
        self.scalar_encoder = nn.Sequential(
            nn.Linear(scalar_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        *,
        control_feats: torch.Tensor,
        candidate_history_feats: torch.Tensor,
        scalar_feats: torch.Tensor,
    ) -> torch.Tensor:
        control_token = self.control_encoder(control_feats)
        history_token = self.history_encoder(candidate_history_feats)
        scalar_token = self.scalar_encoder(scalar_feats)
        fused = torch.cat([control_token, history_token, scalar_token], dim=-1)
        return self.head(fused).squeeze(-1)


def compute_binary_metrics(logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = probs >= float(threshold)
    labels_bool = labels >= 0.5
    tp = float(((preds == 1) & (labels_bool == 1)).sum().item())
    tn = float(((preds == 0) & (labels_bool == 0)).sum().item())
    fp = float(((preds == 1) & (labels_bool == 0)).sum().item())
    fn = float(((preds == 0) & (labels_bool == 1)).sum().item())
    precision = tp / max(1.0, tp + fp)
    recall = tp / max(1.0, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-8, precision + recall)
    accuracy = (tp + tn) / max(1.0, tp + tn + fp + fn)
    positive_rate = float(preds.float().mean().item()) if preds.numel() else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_rate": positive_rate,
    }


def ckpt_payload(
    model: CounterPhysAffectedAgentSelector,
    *,
    metrics: dict,
    history: list[dict],
    epoch: int,
    control_dim: int,
    history_dim: int,
    scalar_dim: int,
    hidden_dim: int,
    dropout: float,
) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
        "history": history,
        "epoch": int(epoch),
        "control_dim": int(control_dim),
        "history_dim": int(history_dim),
        "scalar_dim": int(scalar_dim),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
    }
