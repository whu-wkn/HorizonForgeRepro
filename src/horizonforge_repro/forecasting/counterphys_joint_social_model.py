import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return h[-1]


class CounterPhysJointSocialModel(nn.Module):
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
        self.control_step_proj = nn.Sequential(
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
        decoder_in_dim = hidden_dim * 4 + 4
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
        eye = torch.eye(num_neighbors, device=neighbor_mask.device, dtype=torch.bool)[
            None
        ]
        valid = valid & ~eye
        edge_msg = edge_msg * valid[..., None].float()
        denom = valid.float().sum(dim=2, keepdim=True).clamp_min(1.0)
        return edge_msg.sum(dim=2) / denom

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
        flat_hist = neighbor_history_feats.reshape(
            batch_size * num_neighbors, self.history_frames, self.feature_dim
        )
        agent_hist = self.agent_encoder(flat_hist).reshape(
            batch_size, num_neighbors, self.hidden_dim
        )
        cur_feat = neighbor_history_feats[:, :, -1, :]
        cur_xy = cur_feat[..., 0:2]
        rel_target0 = target_future_xy[:, 0, None, :] - cur_xy
        dist_target0 = torch.norm(rel_target0, dim=-1, keepdim=True)
        social_ctx = self._pairwise_social_context(cur_feat, neighbor_mask.bool())
        base_tokens = (
            agent_hist
            + control_global[:, None, :]
            + self.self_state_proj(torch.cat([cur_feat, rel_target0, dist_target0], dim=-1))
            + social_ctx
        )
        encoded = self.scene_encoder(
            base_tokens, src_key_padding_mask=~neighbor_mask.bool()
        )
        denom = neighbor_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        scene_global = (
            encoded * neighbor_mask.float()[:, :, None]
        ).sum(dim=1) / denom

        pred_steps = []
        for step in range(self.future_frames):
            tgt_feat = self.control_step_proj(target_future_feats[:, step, :])[:, None, :]
            tgt_xy = target_future_xy[:, step, None, :]
            cv_xy = neighbor_cv_future_xy[:, :, step, :]
            rel_tgt = tgt_xy - cv_xy
            step_ctx = torch.cat([cv_xy, rel_tgt], dim=-1)
            decoder_in = torch.cat(
                [
                    encoded,
                    scene_global[:, None, :].expand(-1, num_neighbors, -1),
                    social_ctx,
                    tgt_feat.expand(-1, num_neighbors, -1) + self.time_embed.weight[step][None, None, :],
                    step_ctx,
                ],
                dim=-1,
            )
            residual = torch.tanh(self.decoder(decoder_in)) * self.residual_scale
            pred_step = torch.where(
                neighbor_mask[:, :, None],
                cv_xy + residual,
                torch.zeros_like(cv_xy),
            )
            pred_steps.append(pred_step)
        return torch.stack(pred_steps, dim=2)


def compute_social_model_loss(
    pred_xy: torch.Tensor,
    gt_xy: torch.Tensor,
    target_future_xy: torch.Tensor,
    neighbor_mask: torch.Tensor,
    min_target_dist_m: torch.Tensor,
    interaction_weight: float = 1.5,
    interaction_radius_m: float = 8.0,
    fde_weight: float = 2.0,
) -> torch.Tensor:
    per_step = F.smooth_l1_loss(pred_xy, gt_xy, reduction="none").mean(dim=-1)
    time_weights = torch.linspace(
        1.0, 2.0, per_step.shape[-1], device=per_step.device
    )[None, None, :]
    weighted_per_step = per_step * time_weights
    per_agent = weighted_per_step.mean(dim=-1)
    final_step = per_step[:, :, -1]
    agent_weight = 1.0 + interaction_weight * torch.exp(
        -min_target_dist_m / interaction_radius_m
    )
    agent_weight = agent_weight * neighbor_mask.float()
    ade_term = (per_agent * agent_weight).sum() / agent_weight.sum().clamp_min(1.0)
    fde_term = (final_step * agent_weight).sum() / agent_weight.sum().clamp_min(1.0)

    pred_dist = torch.norm(pred_xy - target_future_xy[:, None, :, :], dim=-1)
    gt_dist = torch.norm(gt_xy - target_future_xy[:, None, :, :], dim=-1)
    closeness_penalty = torch.relu((gt_dist - pred_dist) - 0.5).mean(dim=-1)
    closeness_term = (closeness_penalty * agent_weight).sum() / agent_weight.sum().clamp_min(1.0)
    return ade_term + fde_weight * fde_term + 0.05 * closeness_term


def social_ckpt_payload(model: CounterPhysJointSocialModel, **extra: object) -> dict:
    payload = {
        "state_dict": model.state_dict(),
        "history_frames": model.history_frames,
        "future_frames": model.future_frames,
        "feature_dim": model.feature_dim,
        "hidden_dim": model.hidden_dim,
        "residual_scale": model.residual_scale,
        "model_type": "joint_social_v1",
    }
    payload.update(extra)
    return payload
