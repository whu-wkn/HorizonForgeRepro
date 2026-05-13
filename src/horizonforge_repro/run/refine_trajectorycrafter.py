import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Run TrajectoryCrafter inference for video refinement.")
    parser.add_argument("--trajcrafter_dir", required=True, help="Path to third_party/trajectorycrafter")
    parser.add_argument("--video_path", required=True, help="Input video path.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--mode", default="gradual", help="TrajectoryCrafter mode: gradual/direct/bullet/zoom")
    parser.add_argument("--fps", type=int, default=10, help="FPS for saved video.")
    parser.add_argument("--video_length", type=int, default=49, help="Number of frames used by the model.")
    parser.add_argument("--stride", type=int, default=1, help="Input sampling stride.")
    parser.add_argument("--max_res", type=int, default=1024, help="Max resolution for processing.")
    parser.add_argument("--device", default="cuda:0", help="Device string, e.g. cuda:0")
    parser.add_argument("--traj_txt", default=None, help="Required if --camera traj. File with 3 lines: theta/phi/r.")
    parser.add_argument(
        "--camera",
        default="traj",
        help="TrajectoryCrafter camera mode: traj or target.",
    )
    parser.add_argument(
        "--target_pose",
        default=None,
        nargs=5,
        type=float,
        help="Required if --camera target: theta phi r x y",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional prompt. If omitted, TrajectoryCrafter generates caption automatically.",
    )
    parser.add_argument(
        "--extra_args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args forwarded to inference.py",
    )
    args = parser.parse_args()

    infer_py = os.path.join(args.trajcrafter_dir, "inference.py")
    if not os.path.exists(infer_py):
        raise FileNotFoundError(f"Cannot find inference.py: {infer_py}")

    cmd = [
        sys.executable,
        infer_py,
        "--video_path",
        args.video_path,
        "--out_dir",
        args.out_dir,
        "--device",
        args.device,
        "--fps",
        str(args.fps),
        "--video_length",
        str(args.video_length),
        "--stride",
        str(args.stride),
        "--max_res",
        str(args.max_res),
        "--mode",
        args.mode,
        "--camera",
        args.camera,
    ]
    if args.traj_txt is not None:
        cmd += ["--traj_txt", args.traj_txt]
    if args.target_pose is not None:
        cmd += ["--target_pose"] + [str(x) for x in args.target_pose]
    if args.prompt is not None:
        cmd += ["--prompt", args.prompt]
    cmd += list(args.extra_args)

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

