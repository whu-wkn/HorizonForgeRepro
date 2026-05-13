import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def _add_unitraj_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    unitraj_dir = repo_root / "third_party" / "UniTraj"
    if unitraj_dir.is_dir():
        unitraj_str = str(unitraj_dir)
        if unitraj_str not in sys.path:
            sys.path.insert(0, unitraj_str)


_add_unitraj_to_path()

from unitraj.models.wayformer.wayformer_utils import (  # noqa: E402
    PerceiverDecoder,
    PerceiverEncoder,
    TrainableQueryProvider,
)


def _yaw_deg_to_rot(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _world_to_local(points_world: np.ndarray, ref_translation: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    rot = _yaw_deg_to_rot(ref_yaw_deg)
    return (points_world - ref_translation[None, :]) @ rot


def _compute_heading_deg_from_positions(positions_xyz: np.ndarray, fallback_yaw_deg: float = 0.0) -> np.ndarray:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float32)
    yaw_deg = np.full((positions_xyz.shape[0],), float(fallback_yaw_deg), dtype=np.float32)
    if positions_xyz.shape[0] < 2:
        return yaw_deg
    diffs = np.zeros((positions_xyz.shape[0], 2), dtype=np.float32)
    diffs[0] = positions_xyz[1, :2] - positions_xyz[0, :2]
    diffs[1:] = positions_xyz[1:, :2] - positions_xyz[:-1, :2]
    for i in range(positions_xyz.shape[0]):
        dx, dy = diffs[i]
        if abs(float(dx)) + abs(float(dy)) > 1e-6:
            yaw_deg[i] = math.degrees(math.atan2(float(dy), float(dx)))
        elif i > 0:
            yaw_deg[i] = yaw_deg[i - 1]
    return yaw_deg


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


def _compute_seq_features(
    positions_xyz: np.ndarray,
    yaw_deg: np.ndarray,
    box_size_xyz: Optional[np.ndarray] = None,
) -> np.ndarray:
    positions_xyz = np.asarray(positions_xyz, dtype=np.float32)
    yaw_deg = np.asarray(yaw_deg, dtype=np.float32)
    n = positions_xyz.shape[0]
    feats = np.zeros((n, 9), dtype=np.float32)
    feats[:, 0:2] = positions_xyz[:, :2]
    deltas = np.zeros((n, 2), dtype=np.float32)
    if n > 1:
        deltas[1:] = positions_xyz[1:, :2] - positions_xyz[:-1, :2]
        deltas[0] = deltas[1]
    feats[:, 2:4] = deltas
    yaw_rad = np.deg2rad(yaw_deg).astype(np.float32)
    feats[:, 4] = np.sin(yaw_rad)
    feats[:, 5] = np.cos(yaw_rad)
    if box_size_xyz is not None:
        box_size_xyz = np.asarray(box_size_xyz, dtype=np.float32)
        if box_size_xyz.ndim == 2:
            feats[:, 6:9] = box_size_xyz[:, :3]
        else:
            feats[:, 6:9] = box_size_xyz[:3][None, :]
    return feats


def _transform_sample_to_future_frame(sample: dict) -> dict:
    history_frames = int(sample["history_frames"])
    future_frames = int(sample["future_frames"])
    target_world = np.asarray(sample["target"]["states"]["positions_world_xyz"], dtype=np.float32)
    target_yaw_deg = np.asarray(sample["target"]["states"]["yaw_deg"], dtype=np.float32)

    target_future_world = target_world[history_frames : history_frames + future_frames]
    if target_future_world.shape[0] == 0:
        raise ValueError("sample has empty target future")

    ref_translation = target_future_world[0].copy()
    ref_yaw_deg = float(target_yaw_deg[history_frames]) if len(target_yaw_deg) > history_frames else float(target_yaw_deg[-1])

    target_future_local = _world_to_local(target_future_world, ref_translation, ref_yaw_deg)
    target_future_yaw_local = target_yaw_deg[history_frames : history_frames + future_frames] - ref_yaw_deg

    neighbors = []
    for neighbor in sample["neighbors"]:
        nbr_world = np.asarray(neighbor["states"]["positions_world_xyz"], dtype=np.float32)
        nbr_yaw_deg = np.asarray(neighbor["states"]["yaw_deg"], dtype=np.float32)
        nbr_local = _world_to_local(nbr_world, ref_translation, ref_yaw_deg)
        neighbors.append(
            {
                "instance_id": str(neighbor["instance_id"]),
                "class_name": str(neighbor.get("class_name", "Vehicle")),
                "positions_local_xyz": nbr_local,
                "yaw_local_deg": nbr_yaw_deg - ref_yaw_deg,
                "box_size_xyz": np.asarray(neighbor["box_size_xyz"], dtype=np.float32),
            }
        )

    return {
        "scene_id": str(sample["scene_id"]),
        "target_instance_id": str(sample["target_instance_id"]),
        "center_frame": int(sample["center_frame"]),
        "history_frames": history_frames,
        "future_frames": future_frames,
        "target_future_local_xyz": target_future_local,
        "target_future_yaw_local_deg": target_future_yaw_local,
        "neighbors_local": neighbors,
    }


class CounterPhysWayformerResponseDataset(Dataset):
    def __init__(
        self,
        samples_json: str,
        split: str = "train",
        val_ratio: float = 0.2,
        seed: int = 42,
        max_context_neighbors: int = 6,
        max_samples: Optional[int] = None,
    ) -> None:
        with open(samples_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw

        examples = []
        for sample in samples:
            transformed = _transform_sample_to_future_frame(sample)
            history_frames = transformed["history_frames"]
            future_frames = transformed["future_frames"]
            target_future_xyz = transformed["target_future_local_xyz"]
            target_future_yaw = transformed["target_future_yaw_local_deg"]
            neighbors = transformed["neighbors_local"]

            for i, neighbor in enumerate(neighbors):
                nbr_local = neighbor["positions_local_xyz"]
                nbr_hist = nbr_local[:history_frames]
                nbr_fut = nbr_local[history_frames : history_frames + future_frames]
                nbr_yaw = neighbor["yaw_local_deg"]
                others = []
                responder_last = nbr_hist[-1, :2]
                for j, other in enumerate(neighbors):
                    if j == i:
                        continue
                    other_hist = other["positions_local_xyz"][:history_frames]
                    dist = float(np.linalg.norm(other_hist[-1, :2] - responder_last))
                    others.append((dist, other))
                others.sort(key=lambda x: x[0])
                context = [item[1] for item in others[:max_context_neighbors]]
                examples.append(
                    {
                        "scenario_id": f"{transformed['scene_id']}_t{transformed['target_instance_id']}_n{neighbor['instance_id']}_f{transformed['center_frame']}",
                        "scene_id": transformed["scene_id"],
                        "target_instance_id": transformed["target_instance_id"],
                        "neighbor_instance_id": neighbor["instance_id"],
                        "history_frames": history_frames,
                        "future_frames": future_frames,
                        "target_future_xyz": target_future_xyz,
                        "target_future_yaw_deg": target_future_yaw,
                        "neighbor_history_xyz": nbr_hist,
                        "neighbor_history_yaw_deg": nbr_yaw[:history_frames],
                        "neighbor_future_xyz": nbr_fut,
                        "neighbor_future_yaw_deg": nbr_yaw[history_frames : history_frames + future_frames],
                        "neighbor_box_size_xyz": neighbor["box_size_xyz"],
                        "context_neighbors": context,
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
        self.max_context_neighbors = max_context_neighbors

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        history_frames = int(ex["history_frames"])
        future_frames = int(ex["future_frames"])

        target_future_feats = _compute_seq_features(
            ex["target_future_xyz"],
            ex["target_future_yaw_deg"],
            box_size_xyz=np.zeros((future_frames, 3), dtype=np.float32),
        )
        neighbor_history_feats = _compute_seq_features(
            ex["neighbor_history_xyz"],
            ex["neighbor_history_yaw_deg"],
            box_size_xyz=ex["neighbor_box_size_xyz"][:history_frames],
        )
        neighbor_future_xy = np.asarray(ex["neighbor_future_xyz"], dtype=np.float32)[:, :2]
        cv_future_xy = _compute_cv_rollout(
            np.asarray(ex["neighbor_history_xyz"], dtype=np.float32)[:, :2],
            future_len=future_frames,
        )

        context_feats = np.zeros((self.max_context_neighbors, history_frames, 9), dtype=np.float32)
        context_mask = np.ones((self.max_context_neighbors, history_frames), dtype=bool)
        context_ids: List[str] = []
        for slot, neighbor in enumerate(ex["context_neighbors"][: self.max_context_neighbors]):
            context_feats[slot] = _compute_seq_features(
                neighbor["positions_local_xyz"][:history_frames],
                neighbor["yaw_local_deg"][:history_frames],
                box_size_xyz=neighbor["box_size_xyz"][:history_frames],
            )
            context_mask[slot] = False
            context_ids.append(str(neighbor["instance_id"]))

        return {
            "scenario_id": ex["scenario_id"],
            "scene_id": ex["scene_id"],
            "target_instance_id": ex["target_instance_id"],
            "neighbor_instance_id": ex["neighbor_instance_id"],
            "target_future_feats": target_future_feats.astype(np.float32),
            "neighbor_history_feats": neighbor_history_feats.astype(np.float32),
            "context_history_feats": context_feats.astype(np.float32),
            "context_history_pad_mask": context_mask,
            "neighbor_future_xy": neighbor_future_xy.astype(np.float32),
            "cv_future_xy": cv_future_xy.astype(np.float32),
            "context_neighbor_ids": context_ids,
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


class CounterPhysWayformerResponse(nn.Module):
    def __init__(
        self,
        history_frames: int,
        future_frames: int,
        hidden_dim: int = 128,
        max_context_neighbors: int = 6,
        num_latents: int = 32,
        num_encoder_blocks: int = 3,
        num_decoder_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.history_frames = history_frames
        self.future_frames = future_frames
        self.hidden_dim = hidden_dim
        self.max_context_neighbors = max_context_neighbors
        self.input_proj = nn.Linear(9, hidden_dim)
        self.entity_embedding = nn.Embedding(3, hidden_dim)
        self.hist_time_embedding = nn.Parameter(torch.zeros(1, history_frames, hidden_dim))
        self.future_time_embedding = nn.Parameter(torch.zeros(1, future_frames, hidden_dim))
        self.encoder = PerceiverEncoder(
            num_latents=num_latents,
            num_latent_channels=hidden_dim,
            num_cross_attention_heads=num_heads,
            num_self_attention_heads=num_heads,
            num_self_attention_blocks=num_encoder_blocks,
            num_self_attention_layers_per_block=1,
            dropout=dropout,
            residual_dropout=0.0,
        )
        self.decoder = PerceiverDecoder(
            output_query_provider=TrainableQueryProvider(
                num_queries=future_frames,
                num_query_channels=hidden_dim,
                init_scale=0.02,
            ),
            num_latent_channels=hidden_dim,
            num_cross_attention_heads=num_heads,
            num_cross_attention_layers=num_decoder_layers,
            dropout=dropout,
        )
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def _embed_tokens(
        self,
        feats: torch.Tensor,
        entity_type: int,
        temporal_embedding: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(feats)
        x = x + self.entity_embedding.weight[entity_type][None, None, :]
        x = x + temporal_embedding[:, : x.shape[1], :]
        return x

    def forward(
        self,
        target_future_feats: torch.Tensor,
        neighbor_history_feats: torch.Tensor,
        context_history_feats: torch.Tensor,
        context_history_pad_mask: torch.Tensor,
        cv_future_xy: torch.Tensor,
    ) -> torch.Tensor:
        batch = target_future_feats.shape[0]

        target_tokens = self._embed_tokens(target_future_feats, entity_type=0, temporal_embedding=self.future_time_embedding)
        neighbor_tokens = self._embed_tokens(neighbor_history_feats, entity_type=1, temporal_embedding=self.hist_time_embedding)

        ctx = context_history_feats.reshape(
            batch * self.max_context_neighbors,
            self.history_frames,
            context_history_feats.shape[-1],
        )
        ctx_tokens = self._embed_tokens(ctx, entity_type=2, temporal_embedding=self.hist_time_embedding)
        ctx_tokens = ctx_tokens.reshape(batch, self.max_context_neighbors * self.history_frames, self.hidden_dim)
        ctx_pad = context_history_pad_mask.reshape(batch, self.max_context_neighbors * self.history_frames)

        tokens = torch.cat([target_tokens, neighbor_tokens, ctx_tokens], dim=1)
        token_pad = torch.cat(
            [
                torch.zeros((batch, self.future_frames), dtype=torch.bool, device=tokens.device),
                torch.zeros((batch, self.history_frames), dtype=torch.bool, device=tokens.device),
                ctx_pad.to(torch.bool),
            ],
            dim=1,
        )

        latent = self.encoder(tokens, pad_mask=token_pad)
        decoded = self.decoder(latent)
        residual_xy = self.output_head(decoded)
        return cv_future_xy + residual_xy


@torch.no_grad()
def compute_response_metrics(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> dict:
    diff = torch.norm(pred_xy - gt_xy, dim=-1)
    ade = diff.mean(dim=-1)
    fde = diff[:, -1]
    return {
        "ADE": float(ade.mean().item()),
        "FDE": float(fde.mean().item()),
    }


@torch.no_grad()
def export_prediction_preview(
    batch: dict,
    pred_xy: torch.Tensor,
    out_path: str,
) -> None:
    pred = pred_xy[0].detach().cpu().numpy()
    gt = batch["neighbor_future_xy"][0].detach().cpu().numpy()
    hist = batch["neighbor_history_feats"][0].detach().cpu().numpy()[:, :2]
    target = batch["target_future_feats"][0].detach().cpu().numpy()[:, :2]
    context = batch["context_history_feats"][0].detach().cpu().numpy()[:, :, :2]
    context_mask = batch["context_history_pad_mask"][0].detach().cpu().numpy()

    plt.figure(figsize=(7, 7))
    for i in range(context.shape[0]):
        valid = ~context_mask[i]
        if valid.any():
            pts = context[i][valid]
            plt.plot(pts[:, 0], pts[:, 1], color="lightgray", linewidth=1.0, alpha=0.9)
    plt.plot(target[:, 0], target[:, 1], color="#2F6BFF", linewidth=2.5, label="Target Future")
    plt.plot(hist[:, 0], hist[:, 1], color="black", linewidth=2.5, label="Responder History")
    plt.plot(gt[:, 0], gt[:, 1], color="#1A9C47", linewidth=2.5, label="GT Response")
    plt.plot(pred[:, 0], pred[:, 1], color="#D84040", linewidth=2.5, label="Pred Response")
    plt.scatter(hist[-1, 0], hist[-1, 1], color="orange", s=45, label="Current")
    plt.axis("equal")
    plt.grid(True, alpha=0.2)
    plt.legend(loc="best")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()
