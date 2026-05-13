import argparse
import json
import os
import subprocess
import sys
from typing import Tuple

import numpy as np
from PIL import Image


def _read_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _read_mask(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def _crop_from_mask(
    image: np.ndarray,
    mask: np.ndarray,
    padding: float,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Visible mask is empty; cannot derive a crop.")

    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1

    w = x1 - x0
    h = y1 - y0
    pad_x = int(round(w * padding))
    pad_y = int(round(h * padding))

    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(image.shape[1], x1 + pad_x)
    y1 = min(image.shape[0], y1 + pad_y)

    crop = image[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]
    return crop, crop_mask, (x0, y0, x1, y1)


def _save_image(arr: np.ndarray, path: str, mode: str) -> None:
    Image.fromarray(arr, mode=mode).save(path)


def _compose_rgba(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = np.where(mask > 0, 255, 0).astype(np.uint8)
    return np.dstack([image.astype(np.uint8), alpha])


def _run_command(cmd: list[str]) -> None:
    printable = " ".join(cmd)
    print(f"[run] {printable}")
    env = os.environ.copy()
    src_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        src_root if not existing_pythonpath else f"{src_root}:{existing_pythonpath}"
    )
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Minimal mesh harvesting pipeline: full image + visible mask -> crop -> "
            "pix2gestalt amodal completion -> Hunyuan3D shape generation."
        )
    )
    parser.add_argument("--input_image", required=True, help="Full RGB frame or object crop.")
    parser.add_argument("--visible_mask", required=True, help="Visible modal mask aligned with --input_image.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument(
        "--auto_crop",
        action="store_true",
        help="Crop the input image to the visible mask bounding box with padding.",
    )
    parser.add_argument(
        "--crop_padding",
        type=float,
        default=0.15,
        help="Relative bbox padding used when --auto_crop is enabled.",
    )
    parser.add_argument(
        "--skip_pix2gestalt",
        action="store_true",
        help="Skip amodal completion and feed the visible crop directly into Hunyuan3D.",
    )
    parser.add_argument(
        "--stop_after_crop",
        action="store_true",
        help="Only save the visible crop/mask and manifest, then exit.",
    )
    parser.add_argument(
        "--stop_after_pix2gestalt",
        action="store_true",
        help="Run through pix2gestalt, write manifest, then exit before Hunyuan3D.",
    )
    parser.add_argument(
        "--pix2gestalt_dir",
        default=None,
        help="Path to third_party/pix2gestalt, required unless --skip_pix2gestalt is set.",
    )
    parser.add_argument("--pix2gestalt_config", default=None, help="pix2gestalt config yaml.")
    parser.add_argument("--pix2gestalt_ckpt", default=None, help="pix2gestalt checkpoint path.")
    parser.add_argument("--pix2gestalt_device", default="cuda:0")
    parser.add_argument("--pix2gestalt_guidance_scale", type=float, default=2.0)
    parser.add_argument("--pix2gestalt_samples", type=int, default=4)
    parser.add_argument("--pix2gestalt_steps", type=int, default=200)
    parser.add_argument(
        "--pix2gestalt_choice",
        type=int,
        default=0,
        help="Which reconstruction sample to forward into Hunyuan3D.",
    )
    parser.add_argument("--hunyuan3d_dir", required=True, help="Path to local Hunyuan3D-2 repository.")
    parser.add_argument(
        "--hunyuan_model_path",
        default="tencent/Hunyuan3D-2mini",
        help="Hunyuan model id or local weights directory.",
    )
    parser.add_argument(
        "--hunyuan_subfolder",
        default="hunyuan3d-dit-v2-mini",
        help="Hunyuan shape model subfolder.",
    )
    parser.add_argument(
        "--hunyuan_extra_vae_model_path",
        default=None,
        help="Optional Hunyuan VAE model id or local path.",
    )
    parser.add_argument(
        "--hunyuan_extra_vae_subfolder",
        default=None,
        help="Optional Hunyuan VAE subfolder.",
    )
    parser.add_argument(
        "--hunyuan_extra_vae_variant",
        default=None,
        help="Optional Hunyuan VAE checkpoint variant.",
    )
    parser.add_argument(
        "--hunyuan_variant",
        default="fp16",
        help="Hunyuan checkpoint variant.",
    )
    parser.add_argument("--hunyuan_device", default="cuda")
    parser.add_argument(
        "--hunyuan_run_rembg",
        action="store_true",
        help="Run Hunyuan3D-2 official background removal before shape generation.",
    )
    parser.add_argument("--hunyuan_seed", type=int, default=12345)
    parser.add_argument("--hunyuan_num_inference_steps", type=int, default=50)
    parser.add_argument("--hunyuan_octree_resolution", type=int, default=380)
    parser.add_argument("--hunyuan_num_chunks", type=int, default=20000)
    parser.add_argument(
        "--hunyuan_run_texgen",
        action="store_true",
        help="Run Hunyuan3D Paint after shape generation.",
    )
    parser.add_argument(
        "--hunyuan_texgen_model_path",
        default=None,
        help="Optional Hunyuan3D Paint model id or local path.",
    )
    parser.add_argument(
        "--hunyuan_texgen_subfolder",
        default="hunyuan3d-paint-v2-0",
        help="Hunyuan3D Paint subfolder.",
    )
    parser.add_argument(
        "--hunyuan_texgen_device",
        default=None,
        help="Optional device override for Hunyuan3D Paint.",
    )
    parser.add_argument("--mesh_filename", default="mesh.glb")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    image = _read_rgb(args.input_image)
    mask = _read_mask(args.visible_mask)
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image/mask size mismatch: image={image.shape[:2]} mask={mask.shape[:2]}"
        )

    if args.auto_crop:
        crop, crop_mask, bbox_xyxy = _crop_from_mask(image, mask, args.crop_padding)
    else:
        crop = image
        crop_mask = mask
        bbox_xyxy = (0, 0, image.shape[1], image.shape[0])

    visible_dir = os.path.join(out_dir, "visible")
    os.makedirs(visible_dir, exist_ok=True)
    visible_crop_path = os.path.join(visible_dir, "crop_visible.png")
    visible_mask_path = os.path.join(visible_dir, "crop_mask.png")
    visible_rgba_path = os.path.join(visible_dir, "crop_visible_rgba.png")
    _save_image(crop.astype(np.uint8), visible_crop_path, "RGB")
    _save_image(crop_mask.astype(np.uint8), visible_mask_path, "L")
    _save_image(_compose_rgba(crop, crop_mask), visible_rgba_path, "RGBA")

    mesh_input_path = visible_rgba_path
    pix2gestalt_dir = None
    recon_dir = None
    selected_recon_path = None

    if not args.skip_pix2gestalt and not args.stop_after_crop:
        required = {
            "pix2gestalt_dir": args.pix2gestalt_dir,
            "pix2gestalt_config": args.pix2gestalt_config,
            "pix2gestalt_ckpt": args.pix2gestalt_ckpt,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(
                f"Missing pix2gestalt arguments: {', '.join(missing)}. "
                "Provide them or use --skip_pix2gestalt."
            )

        pix2gestalt_dir = os.path.abspath(args.pix2gestalt_dir)
        recon_dir = os.path.join(out_dir, "pix2gestalt")
        os.makedirs(recon_dir, exist_ok=True)

        _run_command(
            [
                sys.executable,
                "-m",
                "horizonforge_repro.run.complete_with_pix2gestalt",
                "--pix2gestalt_dir",
                pix2gestalt_dir,
                "--sd_config",
                os.path.abspath(args.pix2gestalt_config),
                "--model_ckpt",
                os.path.abspath(args.pix2gestalt_ckpt),
                "--input_image",
                visible_crop_path,
                "--visible_mask",
                visible_mask_path,
                "--out_dir",
                recon_dir,
                "--device",
                args.pix2gestalt_device,
                "--guidance_scale",
                str(args.pix2gestalt_guidance_scale),
                "--n_samples",
                str(args.pix2gestalt_samples),
                "--ddim_steps",
                str(args.pix2gestalt_steps),
            ]
        )

        selected_recon_path = os.path.join(
            recon_dir, f"recon_{args.pix2gestalt_choice:02d}.png"
        )
        if not os.path.exists(selected_recon_path):
            raise FileNotFoundError(
                f"pix2gestalt output not found: {selected_recon_path}"
            )
        mesh_input_path = selected_recon_path

    mesh_dir = os.path.join(out_dir, "mesh")
    mesh_output_path = os.path.join(mesh_dir, args.mesh_filename)
    if not args.stop_after_crop and not args.stop_after_pix2gestalt:
        os.makedirs(mesh_dir, exist_ok=True)
        mesh_cmd = [
            sys.executable,
            "-m",
            "horizonforge_repro.run.generate_mesh_with_hunyuan3d",
            "--hunyuan3d_dir",
            os.path.abspath(args.hunyuan3d_dir),
            "--input_image",
            mesh_input_path,
            "--out_dir",
            mesh_dir,
            "--model_path",
            args.hunyuan_model_path,
            "--subfolder",
            args.hunyuan_subfolder,
            "--variant",
            args.hunyuan_variant,
            "--device",
            args.hunyuan_device,
            "--seed",
            str(args.hunyuan_seed),
            "--num_inference_steps",
            str(args.hunyuan_num_inference_steps),
            "--octree_resolution",
            str(args.hunyuan_octree_resolution),
            "--num_chunks",
            str(args.hunyuan_num_chunks),
            "--mesh_filename",
            args.mesh_filename,
        ]
        if args.hunyuan_extra_vae_model_path:
            mesh_cmd.extend(
                ["--extra_vae_model_path", args.hunyuan_extra_vae_model_path]
            )
        if args.hunyuan_extra_vae_subfolder:
            mesh_cmd.extend(
                ["--extra_vae_subfolder", args.hunyuan_extra_vae_subfolder]
            )
        if args.hunyuan_extra_vae_variant:
            mesh_cmd.extend(
                ["--extra_vae_variant", args.hunyuan_extra_vae_variant]
            )
        if args.hunyuan_run_rembg:
            mesh_cmd.append("--run_rembg")
        if args.hunyuan_run_texgen:
            mesh_cmd.append("--run_texgen")
        if args.hunyuan_texgen_model_path:
            mesh_cmd.extend(["--texgen_model_path", args.hunyuan_texgen_model_path])
        if args.hunyuan_texgen_subfolder:
            mesh_cmd.extend(["--texgen_subfolder", args.hunyuan_texgen_subfolder])
        if args.hunyuan_texgen_device:
            mesh_cmd.extend(["--texgen_device", args.hunyuan_texgen_device])
        _run_command(mesh_cmd)
    else:
        mesh_output_path = None

    manifest = {
        "input_image": os.path.abspath(args.input_image),
        "visible_mask": os.path.abspath(args.visible_mask),
        "auto_crop": bool(args.auto_crop),
        "bbox_xyxy": [int(v) for v in bbox_xyxy],
        "visible_crop_path": visible_crop_path,
        "visible_mask_path": visible_mask_path,
        "visible_rgba_path": visible_rgba_path,
        "skip_pix2gestalt": bool(args.skip_pix2gestalt),
        "pix2gestalt_dir": pix2gestalt_dir,
        "pix2gestalt_output_dir": recon_dir,
        "selected_reconstruction": selected_recon_path,
        "mesh_input_path": mesh_input_path,
        "mesh_output_path": mesh_output_path,
        "hunyuan3d_dir": os.path.abspath(args.hunyuan3d_dir),
        "hunyuan_model_path": args.hunyuan_model_path,
        "hunyuan_subfolder": args.hunyuan_subfolder,
        "hunyuan_extra_vae_model_path": args.hunyuan_extra_vae_model_path,
        "hunyuan_extra_vae_subfolder": args.hunyuan_extra_vae_subfolder,
        "hunyuan_extra_vae_variant": args.hunyuan_extra_vae_variant,
        "hunyuan_variant": args.hunyuan_variant,
        "hunyuan_run_rembg": bool(args.hunyuan_run_rembg),
        "hunyuan_seed": args.hunyuan_seed,
        "hunyuan_num_inference_steps": args.hunyuan_num_inference_steps,
        "hunyuan_octree_resolution": args.hunyuan_octree_resolution,
        "hunyuan_num_chunks": args.hunyuan_num_chunks,
        "hunyuan_run_texgen": bool(args.hunyuan_run_texgen),
        "hunyuan_texgen_model_path": args.hunyuan_texgen_model_path,
        "hunyuan_texgen_subfolder": args.hunyuan_texgen_subfolder,
        "hunyuan_texgen_device": args.hunyuan_texgen_device,
        "stop_after_crop": bool(args.stop_after_crop),
        "stop_after_pix2gestalt": bool(args.stop_after_pix2gestalt),
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[ok] wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
