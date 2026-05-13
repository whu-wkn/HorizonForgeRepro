import argparse
import os
import sys
from typing import Optional

import numpy as np
import json


def _add_drivestudio_to_path(drivestudio_dir: str) -> None:
    # Ensure DriveStudio imports work regardless of current working directory.
    sys.path.insert(0, os.path.abspath(drivestudio_dir))


def _load_cfg(ckpt_path: str, cfg_path: Optional[str]) -> "object":
    from omegaconf import OmegaConf

    if cfg_path is not None:
        return OmegaConf.load(cfg_path)

    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    default_cfg = os.path.join(ckpt_dir, "config.yaml")
    if not os.path.exists(default_cfg):
        raise FileNotFoundError(
            f"Config not found. Provide --cfg, or ensure {default_cfg} exists."
        )
    return OmegaConf.load(default_cfg)


def main():
    parser = argparse.ArgumentParser(
        description="Render DriveStudio/OmniRe Gaussian novel views with custom camera poses."
    )
    parser.add_argument("--drivestudio_dir", required=True, help="Path to third_party/drivestudio")
    parser.add_argument("--ckpt", required=True, help="Path to OmniRe checkpoint (.pt/.pth) or ckpt directory checkpoint file.")
    parser.add_argument(
        "--cfg",
        default=None,
        help="Optional path to DriveStudio config yaml. If omitted, uses <ckpt_dir>/config.yaml",
    )
    parser.add_argument(
        "--poses_np",
        default=None,
        help="Optional numpy file with shape (T,4,4), each is camera-to-world pose.",
    )
    parser.add_argument(
        "--traj_type",
        default="front_center_interp",
        help="If --poses_np is not provided, use DriveStudio's novel trajectory generator with this type.",
    )
    parser.add_argument(
        "--target_frames",
        type=int,
        default=100,
        help="If --poses_np is not provided, number of frames to generate in the novel trajectory.",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for mp4.",
    )
    parser.add_argument("--out_mp4", default="novel_view.mp4", help="Output mp4 filename.")
    parser.add_argument("--fps", type=int, default=10, help="Output video fps.")
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra OmegaConf overrides, passed to config merge.",
    )

    # ---- Optional trajectory edits for rigid objects (vehicles/rigid nodes) ----
    # This approximates HorizonForge's multi-agent trajectory control by directly editing
    # OmniRe's RigidNodes instance trajectories in world coordinates.
    parser.add_argument("--edit_instances_json", default=None, help="Path to edits JSON.")
    # Single-instance shortcuts
    parser.add_argument("--edit_instance_id", type=int, default=None, help="RigidNodes instance id to edit.")
    parser.add_argument(
        "--edit_offset_xyz",
        default=None,
        help="dx,dy,dz in world coordinates. Example: --edit_offset_xyz 0,0,2",
    )
    parser.add_argument(
        "--edit_yaw_deg",
        default=None,
        type=float,
        help="Optional yaw delta (degrees) around world Z axis.",
    )
    parser.add_argument("--edit_frame_start", type=int, default=0, help="Edit start frame index (within scene).")
    parser.add_argument("--edit_frame_end", type=int, default=-1, help="Edit end frame index (within scene), -1 means end.")
    parser.add_argument(
        "--edit_set_visible",
        action="store_true",
        help="If set, also marks the instance visible (instances_fv=True) in the edited frame range.",
    )
    args = parser.parse_args()

    _add_drivestudio_to_path(args.drivestudio_dir)

    # Import DriveStudio after sys.path is adjusted.
    from omegaconf import OmegaConf
    import torch
    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str
    from models.video_utils import render_novel_views

    cfg = _load_cfg(args.ckpt, args.cfg)

    # Merge CLI overrides (e.g., dataset=waymo/5cams, data.scene_idx=..., ...).
    if len(args.opts) > 0:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_cli(args.opts))

    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, args.out_mp4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = DrivingDataset(data_cfg=cfg.data)

    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer,
        num_timesteps=getattr(dataset, "num_img_timesteps", None),
        model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),
        num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,
        scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=device,
    )

    trainer.resume_from_checkpoint(ckpt_path=args.ckpt, load_only_model=True)
    trainer.set_eval()

    # ---- Load poses for ego/camera trajectory ----
    if args.poses_np is not None:
        poses = np.load(args.poses_np)
        if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
            raise ValueError(f"--poses_np must have shape (T,4,4), got {poses.shape}")
        traj = torch.from_numpy(poses).float()
    else:
        # Generate a novel camera trajectory using DriveStudio's built-in interpolators.
        novel = dataset.get_novel_render_traj(
            traj_types=[args.traj_type], target_frames=args.target_frames
        )
        if args.traj_type not in novel:
            raise KeyError(
                f"traj_type {args.traj_type} not found in novel trajs. Available: {list(novel.keys())}"
            )
        traj = novel[args.traj_type]

    # DriveStudio's pixel_source.prepare_novel_view_render_data builds rays on the
    # pixel_source device and render_novel_views later moves batched frame data to
    # CUDA. Keep the trajectory on the pixel_source device here to avoid cpu/cuda
    # mismatches during ray construction.
    pixel_device = getattr(dataset.pixel_source, "device", torch.device("cpu"))
    traj = traj.to(pixel_device)

    # DriveStudio's pixel_source.prepare_novel_view_render_data expects cam_to_world matrices.
    render_data = dataset.prepare_novel_view_render_data(traj)

    # ---- Apply rigid-instance trajectory edits (optional) ----
    edits = []
    if args.edit_instances_json is not None:
        with open(args.edit_instances_json, "r", encoding="utf-8") as f:
            edits = json.load(f)
    elif args.edit_instance_id is not None:
        if args.edit_offset_xyz is None and args.edit_yaw_deg is None:
            raise ValueError("Provide either --edit_offset_xyz or --edit_yaw_deg (or use --edit_instances_json).")
        edits = [
            {
                "instance_id": args.edit_instance_id,
                "frame_start": args.edit_frame_start,
                "frame_end": args.edit_frame_end,
                "offset_xyz": args.edit_offset_xyz,
                "offset_heading_deg": args.edit_yaw_deg,
                "set_visible": bool(args.edit_set_visible),
            }
        ]

    if edits:
        rigid = trainer.models.get("RigidNodes", None)
        if rigid is None:
            # Some configs may name the model differently; fail loudly with keys.
            raise KeyError(
                f"Trainer has no 'RigidNodes' model. Available model keys: {list(trainer.models.keys())}"
            )

        # Ensure edits are on the correct device
        rigid_instances_trans = rigid.instances_trans
        rigid_instances_quats = rigid.instances_quats
        num_frames = rigid_instances_trans.shape[0]
        num_instances = rigid_instances_trans.shape[1]

        from models.gaussians.basics import quat_mult

        for e in edits:
            ins_id = int(e["instance_id"])
            if not (0 <= ins_id < num_instances):
                raise ValueError(f"instance_id {ins_id} out of range [0,{num_instances}).")

            frame_start = int(e.get("frame_start", 0))
            frame_end = int(e.get("frame_end", -1))
            if frame_end == -1:
                frame_end = num_frames
            frame_start = max(0, frame_start)
            frame_end = min(num_frames, frame_end)
            if frame_end <= frame_start:
                continue

            # Translation offset
            offset_xyz = e.get("offset_xyz", None)
            if isinstance(offset_xyz, str):
                parts = [float(x.strip()) for x in offset_xyz.split(",")]
                if len(parts) != 3:
                    raise ValueError("--edit_offset_xyz must be dx,dy,dz (3 numbers)")
                offset_xyz = parts
            if offset_xyz is not None:
                offset_t = torch.tensor(offset_xyz, dtype=rigid_instances_trans.dtype, device=rigid_instances_trans.device)
                rigid_instances_trans.data[frame_start:frame_end, ins_id, :] += offset_t

            # Yaw rotation delta (world Z axis)
            yaw_deg = e.get("offset_heading_deg", None)
            if yaw_deg is None:
                # also accept 'edit_yaw_deg' / 'yaw_deg' style keys
                yaw_deg = e.get("yaw_deg", None)
            if yaw_deg is not None:
                yaw_rad = float(yaw_deg) * np.pi / 180.0
                half = yaw_rad / 2.0
                q_delta = torch.tensor(
                    [np.cos(half), 0.0, 0.0, np.sin(half)],
                    dtype=rigid_instances_quats.dtype,
                    device=rigid_instances_quats.device,
                )
                q_cur = rigid_instances_quats.data[frame_start:frame_end, ins_id, :]
                rigid_instances_quats.data[frame_start:frame_end, ins_id, :] = quat_mult(
                    q_delta, q_cur.reshape(-1, 4)
                ).reshape(q_cur.shape)

            # Optionally mark instance visible in the edited range
            if bool(e.get("set_visible", False)):
                # instances_fv: (num_frame, num_instances)
                rigid.instances_fv[frame_start:frame_end, ins_id] = True

        print(f"[ok] applied {len(edits)} rigid-instance trajectory edit(s).")

    render_novel_views(trainer, render_data, save_path, fps=args.fps)

    print(f"[ok] saved: {save_path}")


if __name__ == "__main__":
    main()
