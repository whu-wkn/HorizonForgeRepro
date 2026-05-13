from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_SRC = REPO_ROOT / "src"
TRAFFICBOTS_SRC = REPO_ROOT / "third_party" / "TrafficBotsV1.5" / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))
if str(TRAFFICBOTS_SRC) not in sys.path:
    sys.path.insert(0, str(TRAFFICBOTS_SRC))

from data_modules.data_h5_womd import DataH5womd, DatasetVal  # type: ignore  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from pl_modules.waymo_motion import WaymoMotion  # type: ignore  # noqa: E402
from utils.teacher_forcing import TeacherForcing  # type: ignore  # noqa: E402
from utils.traffic_rule_checker import TrafficRuleChecker  # type: ignore  # noqa: E402

from horizonforge_repro.forecasting.counterphys_intervention_dataset import world_to_local


def _wrap_angle_deg(angle_deg: np.ndarray | float) -> np.ndarray:
    return (np.asarray(angle_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _wrap_angle_rad(angle_rad: np.ndarray | float) -> np.ndarray:
    return (np.asarray(angle_rad, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def _local_to_world(points_local_xyz: np.ndarray, ref_translation_xyz: np.ndarray, ref_yaw_deg: float) -> np.ndarray:
    points_local_xyz = np.asarray(points_local_xyz, dtype=np.float64)
    ref_translation_xyz = np.asarray(ref_translation_xyz, dtype=np.float64)
    yaw = math.radians(float(ref_yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    out = np.zeros_like(points_local_xyz, dtype=np.float64)
    out[:, :2] = points_local_xyz[:, :2] @ rot.T + ref_translation_xyz[None, :2]
    out[:, 2] = points_local_xyz[:, 2] + float(ref_translation_xyz[2])
    return out


def _load_jsonl_rows(path: str, max_records: int | None, allowed_interventions: set[str] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = str(row["intervention"]["name"])
            if allowed_interventions is not None and name not in allowed_interventions:
                continue
            rows.append(row)
            if max_records is not None and len(rows) >= int(max_records):
                break
    return rows


def _clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.clone()
        else:
            out[k] = v
    return out


def _to_torch_batch(row: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(v)
            if np.issubdtype(v.dtype, np.floating):
                t = t.float()
            out[k] = t.unsqueeze(0).to(device)
        elif isinstance(v, str):
            out[k] = [v]
        else:
            out[k] = v
    return out


class InterventionTeacherForcing(TeacherForcing):
    def __init__(
        self,
        *,
        override_valid: torch.Tensor,
        override_pose: torch.Tensor,
        override_motion: torch.Tensor,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.override_valid = override_valid
        self.override_pose = override_pose
        self.override_motion = override_motion

    @torch.no_grad()
    def get(
        self,
        step: int,
        pred_valid: torch.Tensor,
        pred_pose: torch.Tensor,
        pred_motion: torch.Tensor,
    ):
        ag_override, tl_override = super().get(step, pred_valid, pred_pose, pred_motion)
        if step < self.override_valid.shape[2]:
            mask = self.override_valid[:, :, step]
            if mask.any():
                ag_override["valid"] = ag_override["valid"] | mask
                ag_override["pose"] = torch.where(mask.unsqueeze(-1), self.override_pose[:, :, step], ag_override["pose"])
                ag_override["motion"] = torch.where(
                    mask.unsqueeze(-1), self.override_motion[:, :, step], ag_override["motion"]
                )
        return ag_override, tl_override


def _build_target_override(
    batch: dict[str, Any],
    record: dict[str, Any],
    target_idx: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    gt_valid = batch["gt/ag_valid"]
    gt_pose = batch["gt/ag_pose"]
    gt_motion = batch["gt/ag_motion"]
    n_sc, n_ag, n_step = gt_valid.shape
    current_step = int(record["current_step"])
    future_local_xyz = np.asarray(record["intervention"]["dense_target_future_local_xyz"], dtype=np.float64)
    future_local_yaw_deg = np.asarray(record["intervention"]["dense_target_future_local_yaw_deg"], dtype=np.float64)
    future_speed_mps = np.asarray(record["intervention"]["dense_target_future_speed_mps"], dtype=np.float64)
    max_future = max(0, n_step - current_step - 1)
    future_steps = min(int(record["future_steps"]), max_future, future_local_xyz.shape[0])

    ref_translation = np.asarray(record["target"]["ref_world_translation_xyz"], dtype=np.float64)
    ref_yaw_deg = float(record["target"]["ref_world_yaw_deg"])
    world_xyz = _local_to_world(future_local_xyz[:future_steps], ref_translation, ref_yaw_deg)
    world_yaw_rad = np.deg2rad(_wrap_angle_deg(future_local_yaw_deg[:future_steps] + ref_yaw_deg))
    speed_mps = future_speed_mps[:future_steps]

    acc_mps2 = np.zeros((future_steps,), dtype=np.float64)
    prev_spd = float(batch["agent/spd"][0, target_idx, current_step, 0].item())
    if future_steps > 0:
        acc_mps2[0] = (float(speed_mps[0]) - prev_spd) / 0.1
    if future_steps > 1:
        acc_mps2[1:] = (speed_mps[1:] - speed_mps[:-1]) / 0.1

    yaw_rate = np.zeros((future_steps,), dtype=np.float64)
    prev_yaw = float(batch["agent/yaw_bbox"][0, target_idx, current_step, 0].item())
    if future_steps > 0:
        yaw_rate[0] = float(_wrap_angle_rad(world_yaw_rad[0] - prev_yaw)) / 0.1
    if future_steps > 1:
        yaw_rate[1:] = _wrap_angle_rad(world_yaw_rad[1:] - world_yaw_rad[:-1]) / 0.1

    override_valid = torch.zeros((n_sc, n_ag, n_step), dtype=torch.bool, device=device)
    override_pose = torch.zeros((n_sc, n_ag, n_step, 3), dtype=torch.float32, device=device)
    override_motion = torch.zeros((n_sc, n_ag, n_step, 3), dtype=torch.float32, device=device)
    for i in range(future_steps):
        abs_step = current_step + 1 + i
        override_valid[0, target_idx, abs_step] = True
        override_pose[0, target_idx, abs_step, 0] = float(world_xyz[i, 0])
        override_pose[0, target_idx, abs_step, 1] = float(world_xyz[i, 1])
        override_pose[0, target_idx, abs_step, 2] = float(world_yaw_rad[i])
        override_motion[0, target_idx, abs_step, 0] = float(speed_mps[i])
        override_motion[0, target_idx, abs_step, 1] = float(acc_mps2[i])
        override_motion[0, target_idx, abs_step, 2] = float(yaw_rate[i])
    return override_valid, override_pose, override_motion, future_steps


def _build_custom_teacher_forcing(
    model: WaymoMotion,
    override_valid: torch.Tensor,
    override_pose: torch.Tensor,
    override_motion: torch.Tensor,
) -> InterventionTeacherForcing:
    cfg = OmegaConf.to_container(model.hparams.teacher_forcing_joint_future_pred, resolve=True)
    assert isinstance(cfg, dict)
    return InterventionTeacherForcing(
        override_valid=override_valid,
        override_pose=override_pose,
        override_motion=override_motion,
        **cfg,
    )


def _load_validation_dataset(h5_path: str) -> DatasetVal:
    data_dir = str(Path(h5_path).resolve().parent)
    dm = DataH5womd(data_dir=data_dir, val_scenarios_dir=None)
    return DatasetVal(h5_path, dm.tensor_size_val, None)


def _get_object_id_vector(batch: dict[str, Any]) -> np.ndarray:
    return batch["history/agent/object_id"][0].detach().cpu().numpy().astype(np.int64)


def _object_id_to_index(object_ids: np.ndarray, object_id: int) -> int:
    hits = np.where(object_ids == int(object_id))[0]
    if hits.size == 0:
        raise KeyError(f"object_id {object_id} not found in history/agent/object_id")
    return int(hits[0])


def _run_controlled_rollout(
    model: WaymoMotion,
    batch: dict[str, Any],
    record: dict[str, Any],
    n_joint_future: int,
) -> tuple[Any, np.ndarray, int]:
    work_batch = _clone_batch(batch)
    work_batch = model.pre_processing(work_batch)
    object_ids = _get_object_id_vector(batch)
    target_object_id = int(record["target"]["object_id"])
    target_idx = _object_id_to_index(object_ids, target_object_id)
    override_valid, override_pose, override_motion, forced_future_steps = _build_target_override(
        batch=work_batch,
        record=record,
        target_idx=target_idx,
        device=next(model.parameters()).device,
    )

    mp_tokens = model.model.mp_encoder(
        work_batch["sc/mp_valid"], work_batch["sc/mp_attr"], work_batch["sc/mp_pose"], work_batch["ref/mp_type"]
    )
    tl_tokens = model.model.tl_encoder.pre_compute(
        tl_valid=work_batch["gt/tl_valid"],
        tl_attr=work_batch["sc/tl_attr"],
        tl_pose=work_batch["sc/tl_pose"],
        **mp_tokens,
    )
    latent_prior = model.model.latent_encoder(
        ag_valid=work_batch["sc/ag_valid"],
        ag_attr=work_batch["sc/ag_attr"],
        ag_motion=work_batch["sc/ag_motion"],
        ag_pose=work_batch["sc/ag_pose"],
        ag_type=work_batch["ref/ag_type"],
        tl_state=work_batch["sc/tl_state"],
        mp_tokens=mp_tokens,
        tl_tokens=tl_tokens,
        posterior=False,
    )
    navi_pred = model.model.navi_predictor(
        ag_valid=work_batch["sc/ag_valid"],
        ag_attr=work_batch["sc/ag_attr"],
        ag_motion=work_batch["sc/ag_motion"],
        ag_pose=work_batch["sc/ag_pose"],
        ag_type=work_batch["ref/ag_type"],
        **mp_tokens,
    )

    ag_tokens = {
        "ag_type": work_batch["ref/ag_type"],
        "ag_size": work_batch["ref/ag_size"],
        "ag_attr": work_batch["sc/ag_attr"],
        "gt_valid": work_batch["gt/ag_valid"],
        "gt_pose": work_batch["gt/ag_pose"],
        "gt_motion": work_batch["gt/ag_motion"],
    }
    ag_tokens = {k: ag_tokens[k].repeat_interleave(n_joint_future, 0) for k in ag_tokens}
    mp_tokens = {k: mp_tokens[k].repeat_interleave(n_joint_future, 0) for k in mp_tokens}
    for k in list(tl_tokens.keys()):
        if tl_tokens[k] is not None:
            tl_tokens[k] = tl_tokens[k].repeat_interleave(n_joint_future, 0)

    if model.hparams.joint_future_pred_deterministic_k0:
        deterministic = torch.zeros_like(ag_tokens["gt_valid"][:, :, 0], dtype=torch.bool)
        deterministic[::n_joint_future] = True
    else:
        deterministic = False

    if latent_prior is None:
        ag_tokens["ag_latent"], ag_tokens["ag_latent_valid"], ag_latent_log_prob = None, None, None
    else:
        latent_prior.repeat_interleave_(n_joint_future, 0)
        ag_tokens["ag_latent"] = latent_prior.sample(deterministic=deterministic)
        ag_tokens["ag_latent_valid"] = latent_prior.valid
        ag_latent_log_prob = latent_prior.log_prob(ag_tokens["ag_latent"])
        ag_latent_log_prob.masked_fill_(~ag_tokens["ag_latent_valid"], 0)

    _ag_dest = work_batch["agent/dest"].repeat_interleave(n_joint_future, 0) if "agent/dest" in work_batch else None
    _ag_goal = work_batch["agent/goal"].repeat_interleave(n_joint_future, 0) if "agent/goal" in work_batch else None
    if navi_pred is None:
        ag_tokens["ag_navi"] = None
        ag_tokens["ag_navi_valid"] = torch.zeros_like(ag_tokens["gt_valid"][:, :, 0], dtype=torch.bool)
        ag_tokens["ag_navi_log_prob"] = torch.zeros_like(work_batch["sc/ag_attr"][:, :, 0]).repeat_interleave(
            n_joint_future, 0
        )
    else:
        navi_pred.repeat_interleave_(n_joint_future, 0)
        ag_tokens["ag_navi"] = navi_pred.sample(deterministic)
        ag_tokens["ag_navi_valid"] = navi_pred.valid
        ag_tokens["ag_navi_log_prob"] = navi_pred.log_prob(ag_tokens["ag_navi"])
        ag_tokens["ag_navi_log_prob"].masked_fill_(~ag_tokens["ag_navi_valid"], 0)
        if model.model.navi_predictor.navi_mode == "goal":
            _ag_goal = ag_tokens["ag_navi"]
        elif model.model.navi_predictor.navi_mode == "dest":
            _ag_dest = ag_tokens["ag_navi"]

    rule_checker = TrafficRuleChecker(
        mp_boundary=work_batch["map/boundary"].repeat_interleave(n_joint_future, 0),
        mp_valid=work_batch["map/valid"].repeat_interleave(n_joint_future, 0),
        mp_type=work_batch["map/type"].repeat_interleave(n_joint_future, 0),
        mp_pos=work_batch["map/pos"].repeat_interleave(n_joint_future, 0),
        mp_dir=work_batch["map/dir"].repeat_interleave(n_joint_future, 0),
        ag_type=ag_tokens["ag_type"],
        ag_size=ag_tokens["ag_size"],
        ag_goal=_ag_goal,
        ag_dest=_ag_dest,
        tl_valid=tl_tokens["tl_token_valid"],
        tl_pose=tl_tokens["tl_token_pose"],
        disable_check=True,
    )
    teacher_forcing = _build_custom_teacher_forcing(
        model=model,
        override_valid=override_valid.repeat_interleave(n_joint_future, 0),
        override_pose=override_pose.repeat_interleave(n_joint_future, 0),
        override_motion=override_motion.repeat_interleave(n_joint_future, 0),
    )
    rollout_buffer = model.rollout(
        ag_tokens=ag_tokens,
        mp_tokens=mp_tokens,
        tl_tokens=tl_tokens,
        tl_state_gt=work_batch["sc/tl_state"].repeat_interleave(n_joint_future, 0),
        teacher_forcing=teacher_forcing,
        rule_checker=rule_checker,
        step_end=model.hparams.time_step_end,
        deterministic_action=True,
    )
    rollout_buffer.flatten_joint_future(n_joint_future)
    rollout_buffer.compute_log_prob(ag_latent_log_prob)
    return rollout_buffer, object_ids, forced_future_steps


def _extract_rollout_rows(
    *,
    rollout_buffer: Any,
    object_ids: np.ndarray,
    record: dict[str, Any],
    forced_future_steps: int,
) -> list[dict[str, Any]]:
    future_steps = int(record["future_steps"])
    start = int(rollout_buffer.step_future_start)
    end = start + future_steps
    pred_pose = rollout_buffer.pred_pose[0, :, :, start:end].detach().cpu().numpy()
    pred_motion = rollout_buffer.pred_motion[0, :, :, start:end].detach().cpu().numpy()
    log_prob = None if rollout_buffer.log_prob is None else rollout_buffer.log_prob[0].detach().cpu().numpy()

    ref_translation = np.asarray(record["target"]["ref_world_translation_xyz"], dtype=np.float64)
    ref_yaw_deg = float(record["target"]["ref_world_yaw_deg"])
    rows: list[dict[str, Any]] = []
    for candidate in record.get("candidate_agents", []):
        object_id = int(candidate["object_id"])
        agent_idx = _object_id_to_index(object_ids, object_id)
        candidate_rollouts = []
        for joint_idx in range(pred_pose.shape[0]):
            world_xyz = np.zeros((future_steps, 3), dtype=np.float64)
            world_xyz[:, :2] = pred_pose[joint_idx, agent_idx, :, :2]
            local_xyz = world_to_local(world_xyz, ref_translation, ref_yaw_deg)
            local_yaw_deg = _wrap_angle_deg(np.rad2deg(pred_pose[joint_idx, agent_idx, :, 2]) - ref_yaw_deg)
            speed_mps = pred_motion[joint_idx, agent_idx, :, 0].astype(np.float64)
            candidate_rollouts.append(
                {
                    "future_local_xyz": local_xyz.tolist(),
                    "source_mode": f"trafficbots_joint_{joint_idx:02d}",
                    "meta": {
                        "joint_future_index": int(joint_idx),
                        "log_prob": None if log_prob is None else float(log_prob[joint_idx, agent_idx]),
                        "forced_future_steps": int(forced_future_steps),
                    },
                    "future_local_yaw_deg": local_yaw_deg.tolist(),
                    "future_speed_mps": speed_mps.tolist(),
                }
            )
        rows.append(
            {
                "scenario_id": str(record["scenario_id"]),
                "current_step": int(record["current_step"]),
                "target_object_id": int(record["target"]["object_id"]),
                "intervention_name": str(record["intervention"]["name"]),
                "candidate_object_id": int(object_id),
                "candidate_rollouts": candidate_rollouts,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export TrafficBots controlled-rollout bank rows for CounterPhys intervention JSONL."
    )
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--intervention_jsonl", required=True)
    parser.add_argument("--h5_path", required=True)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument("--max_records", type=int, default=None)
    parser.add_argument("--intervention_names", nargs="*", default=[])
    parser.add_argument("--n_joint_future", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    allowed_interventions = set(args.intervention_names) if args.intervention_names else None
    records = _load_jsonl_rows(args.intervention_jsonl, args.max_records, allowed_interventions)
    if not records:
        raise SystemExit("no intervention records selected")

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model = WaymoMotion.load_from_checkpoint(args.ckpt, map_location=device)
    model.eval()
    model.to(device)

    dataset = _load_validation_dataset(args.h5_path)
    out_path = Path(args.out_jsonl).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    with torch.no_grad(), out_path.open("w", encoding="utf-8") as fout:
        for record in records:
            episode_idx = int(record["episode_idx"])
            batch_np = dataset[episode_idx]
            if str(batch_np["scenario_id"]) != str(record["scenario_id"]):
                raise RuntimeError(
                    f"scenario_id mismatch for episode {episode_idx}: {batch_np['scenario_id']} vs {record['scenario_id']}"
                )
            batch = _to_torch_batch(batch_np, device)
            rollout_buffer, object_ids, forced_future_steps = _run_controlled_rollout(
                model=model,
                batch=batch,
                record=record,
                n_joint_future=int(args.n_joint_future),
            )
            rollout_rows = _extract_rollout_rows(
                rollout_buffer=rollout_buffer,
                object_ids=object_ids,
                record=record,
                forced_future_steps=forced_future_steps,
            )
            for row in rollout_rows:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_rows += 1

    summary = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "intervention_jsonl": str(Path(args.intervention_jsonl).resolve()),
        "h5_path": str(Path(args.h5_path).resolve()),
        "out_jsonl": str(out_path),
        "num_records": int(len(records)),
        "num_rows": int(total_rows),
        "n_joint_future": int(args.n_joint_future),
        "intervention_names": sorted(allowed_interventions) if allowed_interventions else [],
    }
    out_path.with_suffix(out_path.suffix + ".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
