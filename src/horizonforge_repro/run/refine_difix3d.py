import argparse
import glob
import os
import subprocess
import sys
from typing import List


def _sorted_images(input_dir: str) -> List[str]:
    exts = ["png", "jpg", "jpeg", "webp"]
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(input_dir, f"*.{ext}")))
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description="Run Difix3D+ on an image folder.")
    parser.add_argument("--difix3d_dir", required=True, help="Path to third_party/difix3d")
    parser.add_argument("--model_path", required=True, help="Path to Difix model checkpoint (.pkl/.pt).")
    parser.add_argument("--input_dir", required=True, help="Folder containing input frames (png/jpg).")
    parser.add_argument("--prompt", default="remove degradation", help="Difix prompt.")
    parser.add_argument("--timestep", type=int, default=199, help="Difix timestep (paper uses 199).")
    parser.add_argument("--out_dir", required=True, help="Output folder for enhanced frames.")
    parser.add_argument(
        "--extra_args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args forwarded to inference_difix.py",
    )
    args = parser.parse_args()

    infer_py = os.path.join(args.difix3d_dir, "src", "inference_difix.py")
    if not os.path.exists(infer_py):
        raise FileNotFoundError(f"Cannot find inference script: {infer_py}")

    os.makedirs(args.out_dir, exist_ok=True)
    images = _sorted_images(args.input_dir)
    if not images:
        raise RuntimeError(f"No input images found in {args.input_dir}")

    for img_path in images:
        base = os.path.splitext(os.path.basename(img_path))[0]
        out_subdir = os.path.join(args.out_dir, base)
        os.makedirs(out_subdir, exist_ok=True)

        cmd = [
            sys.executable,
            infer_py,
            "--model_path",
            args.model_path,
            "--input_image",
            img_path,
            "--prompt",
            args.prompt,
            "--output_dir",
            out_subdir,
            "--timestep",
            str(args.timestep),
        ]
        cmd += list(args.extra_args)

        print("[run]", os.path.basename(img_path))
        subprocess.run(cmd, check=True)

    print(f"[ok] refined frames saved under: {args.out_dir}")


if __name__ == "__main__":
    main()

