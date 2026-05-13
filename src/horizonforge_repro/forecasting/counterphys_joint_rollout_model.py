import math
import random
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from horizonforge_repro.forecasting.counterphys_joint_scene_model import (
    compute_cv_rollout,
    compute_xy_features,
    compute_heading_deg_from_positions,
    load_counterphys_samples,
    local_to_world,
    world_to_local,
)


def _sample_key(sample: dict) -> str:
    return f"{sample['scene_id']}_{sample['target_instance_id']}_{sample['center_frame']}"


class CounterPhysJointRolloutDataset(Dataset):
    def __init__(
        self,
        samples_jsons: Iterable[str],
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        max_neighbors: int = 8,
        max_samples: Optional[int] = None,
    ) -> None:
        raw_samples = load_counterphys_samples(samples_jsons)
        examples = []
        for sample in raw_samples:
            history_frames = int(sample["history_frames"])
            future_frames = int(sample["future_frames"])
            target_states = sample["target"]["states"]
            target_local_xyz = np.asarray(
                target_states["positions_local_xyz"], dtype=np.float32
            )
            target_yaw_world = np.asarray(target_states["yaw_deg"], dtype=np.float32)
            if target_local_xyz.shape[0] < history_frames + future_frames:
                continue
            ref_yaw_deg = float(target_yaw_world[history_frames - 1])
            target_future_xy = target_local_xyz[
                history_frames : history_frames + future_frames, :2
            ]
            target_future_yaw = (
                target_yaw_world[history_frames : history_frames + future_frames]
                - ref_yaw_deg
            )

            neighbors = []
            for neighbor in sample.get("neighbors", []):
                neighbor_states = neighbor["states"]
                nbr_local_xyz = np.asarray(
                    neighbor_states["positions_local_xyz"], dtype=np.float32
                )
                nbr_yaw_world = np.asarray(
                    neighbor_states["yaw_deg"], dtype=np.float32
                )
                if nbr_local_xyz.shape[0] < history_frames + future_frames:
                    continue
                nbr_hist_xy = nbr_local_xyz[:history_frames, :2]
                nbr_fut_xy = nbr_local_xyz[
                    history_frames : history_frames + future_frames, :2
                ]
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
        self.max_neighbors = max_neighbors

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        history_frames = int(ex["history_frames"])
        future_frames = int(ex["future_frames"])
        target_future_feats = compute_xy_features(
            ex["target_future_xy"], ex["target_future_yaw_deg"]
        )

        neighbor_history_feats = np.zeros(
            (self.max_neighbors, history_frames, 6), dtype=np.float32
        )
        neighbor_future_xy = np.zeros(
            (self.max_neighbors, future_frames, 2), dtype=np.float32
        )
        neighbor_cv_future_xy = np.zeros(
            (self.max_neighbors, future_frames, 2), dtype=np.float32
        )
        neighbor_mask = np.zeros((self.max_neighbors,), dtype=bool)
        neighbor_ids = [""] * self.max_neighbors
        min_target_dist_m = np.full((self.max_neighbors,), 1e6, dtype=np.float32)

        for slot, neighbor in enumerate(ex["neighbors"][: self.max_neighbors]):
            neighbor_history_feats[slot] = compute_xy_features(
                neighbor["history_xy"], neighbor["history_yaw_deg"]
            )
            neighbor_future_xy[slot] = neighbor["future_xy"]
            neighbor_cv_future_xy[slot] = compute_cv_rollout(
                neighbor["history_xy"], future_len=future_frames
            )
            neighbor_mask[slot] = True
            neighbor_ids[slot] = neighbor["instance_id"]
            dists = np.linalg.norm(
                neighbor["future_xy"] - ex["target_future_xy"], axis=-1
            )
            min_target_dist_m[slot] = float(dists.min())

        return {
            "sample_key": ex["sample_key"],
            "scene_id": ex["scene_id"],
            "target_instance_id": ex["target_instance_id"],
            "center_frame": np.int64(ex["center_frame"]),
            "target_future_xy": ex["target_future_xy"].astype(np.float32),
            "target_future_feats": target_future_feats.astype(np.float32),
            "neighbor_history_feats": neighbor_history_feats,
            "neighbor_future_xy": neighbor_future_xy,
            "neighbor_cv_future_xy": neighbor_cv_future_xy,
            "neighbor_mask": neighbor_mask,
            "neighbor_ids": neighbor_ids,
            "min_target_dist_m": min_target_dist_m,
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


class CounterPhysJointRolloutModel(nn.Module):
    def __init__(
        self,
        history_frames: int,
        future_frames: int,
        feature_dim: int = 6,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        residual_scale: float = 0.75,
    ) -> None:
        super().__init__()
        self.history_frames = history_frames
        self.future_frames = future_frames
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.residual_scale = residual_scale

        self.control_encoder = GRUEncoder(feature_dim, hidden_dim)
        self.agent_encoder = GRUEncoder(feature_dim, hidden_dim)
        self.target_step_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.self_state_proj = nn.Sequential(
            nn.Linear(feature_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2 + 6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embed = nn.Embedding(future_frames, hidden_dim)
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
        decoder_in_dim = hidden_dim * 3 + (feature_dim + 3) + feature_dim
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def _pairwise_social_context(
        self, cur_feat: torch.Tensor, neighbor_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, num_neighbors = cur_feat.shape[:2]
        xi = cur_feat[:, :, None, :].expand(-1, -1, num_neighbors, -1)
        xj = cur_feat[:, None, :, :].expand(-1, num_neighbors, -1, -1)
        rel_pos = xj[..., 0:2] - xi[..., 0:2]
        rel_vel = xj[..., 2:4] - xi[..., 2:4]
        dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        closing = (rel_pos * rel_vel).sum(dim=-1, keepdim=True) / dist.clamp_min(1e-3)
        edge_in = torch.cat([xi, xj, rel_pos, rel_vel, dist, closing], dim=-1)
        edge_msg = self.edge_mlp(edge_in)
        valid = neighbor_mask[:, :, None] & neighbor_mask[:, None, :]
        eye = torch.eye(
            neighbor_mask.shape[1], device=neighbor_mask.device, dtype=torch.bool
        )[None]
        valid = valid & ~eye
        edge_msg = edge_msg * valid[..., None].float()
        denom = valid.float().sum(dim=2, keepdim=True).clamp_min(1.0)
        return edge_msg.sum(dim=2) / denom

    def forward(
        self,
        target_future_feats: torch.Tensor,
        target_future_xy: torch.Tensor,
        neighbor_history_feats: torch.Tensor,
        neighbor_mask: torch.Tensor,
        gt_future_xy: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        batch_size, num_neighbors = neighbor_history_feats.shape[:2]
        control_global = self.control_encoder(target_future_feats)
        hist_feats = neighbor_history_feats.clone()
        preds = []

        for step in range(self.future_frames):
            flat_hist = hist_feats.reshape(
                batch_size * num_neighbors, self.history_frames, self.feature_dim
            )
            hist_enc = self.agent_encoder(flat_hist).reshape(
                batch_size, num_neighbors, self.hidden_dim
            )
            cur_feat = hist_feats[:, :, -1, :]
            cur_xy = cur_feat[..., 0:2]
            cur_vel = cur_feat[..., 2:4]
            target_step_feat = target_future_feats[:, step, :]
            target_step_xy = target_future_xy[:, step, :]
            rel_target = target_step_xy[:, None, :] - cur_xy
            dist_target = torch.norm(rel_target, dim=-1, keepdim=True)
            state_ctx = torch.cat([cur_feat, rel_target, dist_target], dim=-1)

            social_ctx = self._pairwise_social_context(cur_feat, neighbor_mask.bool())
            target_ctx = self.target_step_proj(target_step_feat)[:, None, :]
            tokens = (
                hist_enc
                + control_global[:, None, :]
                + target_ctx
                + self.self_state_proj(state_ctx)
                + social_ctx
                + self.time_embed.weight[step][None, None, :]
            )
            encoded = self.scene_encoder(
                tokens, src_key_padding_mask=~neighbor_mask.bool()
            )
            denom = neighbor_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            scene_global = (
                encoded * neighbor_mask.float()[:, :, None]
            ).sum(dim=1) / denom
            decoder_in = torch.cat(
                [
                    encoded,
                    scene_global[:, None, :].expand(-1, num_neighbors, -1),
                    social_ctx,
                    state_ctx,
                    target_step_feat[:, None, :].expand(-1, num_neighbors, -1),
                ],
                dim=-1,
            )
            cv_next_xy = cur_xy + cur_vel
            delta_xy = torch.tanh(self.decoder(decoder_in)) * self.residual_scale
            pred_next_xy = torch.where(
                neighbor_mask[:, :, None],
                cv_next_xy + delta_xy,
                torch.zeros_like(cv_next_xy),
            )
            preds.append(pred_next_xy)

            hist_next_xy = pred_next_xy
            if self.training and gt_future_xy is not None and teacher_forcing_ratio > 0.0:
                use_teacher = (
                    torch.rand(
                        batch_size, num_neighbors, 1, device=pred_next_xy.device
                    )
                    < teacher_forcing_ratio
                ) & neighbor_mask[:, :, None]
                hist_next_xy = torch.where(
                    use_teacher, gt_future_xy[:, :, step, :], pred_next_xy
                )

            next_vel = hist_next_xy - cur_xy
            yaw = torch.atan2(next_vel[..., 1], next_vel[..., 0])
            next_feat = torch.cat(
                [
                    hist_next_xy,
                    next_vel,
                    torch.sin(yaw)[..., None],
                    torch.cos(yaw)[..., None],
                ],
                dim=-1,
            )
            hist_feats = torch.cat([hist_feats[:, :, 1:, :], next_feat[:, :, None, :]], dim=2)

        return torch.stack(preds, dim=2)


def compute_rollout_loss(
    pred_xy: torch.Tensor,
    gt_xy: torch.Tensor,
    target_future_xy: torch.Tensor,
    neighbor_mask: torch.Tensor,
    min_target_dist_m: torch.Tensor,
    interaction_weight: float = 2.0,
    interaction_radius_m: float = 8.0,
    fde_weight: float = 1.5,
) -> torch.Tensor:
    per_step = torch.nn.functional.smooth_l1_loss(
        pred_xy, gt_xy, reduction="none"
    ).mean(dim=-1)
    agent_weight = 1.0 + interaction_weight * torch.exp(
        -min_target_dist_m / interaction_radius_m
    )
    agent_weight = agent_weight * neighbor_mask.float()
    ade = per_step.mean(dim=-1)
    fde = per_step[:, :, -1]
    weighted_ade = (ade * agent_weight).sum() / agent_weight.sum().clamp_min(1.0)
    weighted_fde = (fde * agent_weight).sum() / agent_weight.sum().clamp_min(1.0)

    pred_dist = torch.norm(
        pred_xy - target_future_xy[:, None, :, :], dim=-1
    )
    gt_dist = torch.norm(gt_xy - target_future_xy[:, None, :, :], dim=-1)
    dist_penalty = torch.relu((gt_dist - pred_dist) - 1.0).mean(dim=-1)
    weighted_penalty = (dist_penalty * agent_weight).sum() / agent_weight.sum().clamp_min(1.0)
    return weighted_ade + fde_weight * weighted_fde + 0.02 * weighted_penalty


def rollout_ckpt_payload(model: CounterPhysJointRolloutModel, **extra: object) -> dict:
    payload = {
        "state_dict": model.state_dict(),
        "history_frames": model.history_frames,
        "future_frames": model.future_frames,
        "feature_dim": model.feature_dim,
        "hidden_dim": model.hidden_dim,
        "residual_scale": model.residual_scale,
        "model_type": "joint_rollout_v1",
    }
    payload.update(extra)
    return payload


def apply_rollout_predictions_to_forecast(
    forecast: dict,
    pred_local_xy: np.ndarray,
    slot_to_meta: dict,
    ref_translation: np.ndarray,
    ref_yaw_deg: float,
    full_len: int,
    future_frames: int,
) -> list[dict]:
    updated_neighbors = []
    for original_idx, neighbor in enumerate(forecast.get("neighbors", [])):
        replacement = None
        for slot, row in slot_to_meta.items():
            if int(row["original_idx"]) != original_idx:
                continue
            pred_xy = pred_local_xy[slot]
            pred_local_xyz = np.concatenate(
                [
                    pred_xy,
                    np.full(
                        (pred_xy.shape[0], 1),
                        row["hist_world"][-1, 2],
                        dtype=np.float32,
                    ),
                ],
                axis=1,
            )
            pred_world_xyz = local_to_world(
                pred_local_xyz, ref_translation, ref_yaw_deg
            ).astype(np.float64)
            pred_world_xyz[:, 2] = row["hist_world"][-1, 2]
            if full_len > future_frames:
                fallback_tail = None
                if neighbor.get("predicted_positions_xyz"):
                    fallback_tail = np.asarray(
                        neighbor["predicted_positions_xyz"], dtype=np.float64
                    )[future_frames:]
                if fallback_tail is None or fallback_tail.shape[0] != full_len - future_frames:
                    fallback_tail = np.repeat(
                        pred_world_xyz[-1:, :], full_len - future_frames, axis=0
                    )
                pred_world_xyz = np.concatenate([pred_world_xyz, fallback_tail], axis=0)
            pred_yaw_deg = compute_heading_deg_from_positions(
                pred_world_xyz, fallback_yaw_deg=float(row["hist_yaw"][-1])
            )
            replacement = dict(neighbor)
            replacement["predicted_positions_xyz"] = pred_world_xyz.tolist()
            replacement["predicted_yaw_deg"] = pred_yaw_deg.tolist()
            replacement["response_mode"] = "joint_rollout_model"
            break
        if replacement is None:
            replacement = dict(neighbor)
        updated_neighbors.append(replacement)
    return updated_neighbors
