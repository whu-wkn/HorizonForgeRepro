import argparse
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image


def _read_rgb(path: str, size: Optional[int] = 256) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None:
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im).astype(np.uint8)


def _read_gray_mask(path: str, size: Optional[int] = 256) -> np.ndarray:
    im = Image.open(path).convert("L")
    if size is not None:
        im = im.resize((size, size), Image.NEAREST)
    return np.asarray(im).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Amodal completion with pix2gestalt for a cropped object.")
    parser.add_argument("--pix2gestalt_dir", required=True, help="Path to third_party/pix2gestalt")
    parser.add_argument("--sd_config", required=True, help="Path to pix2gestalt SD config yaml (OmegaConf).")
    parser.add_argument("--model_ckpt", required=True, help="Path to pix2gestalt .ckpt weights.")
    parser.add_argument("--input_image", required=True, help="Cropped visible input image (should roughly be object-only).")
    parser.add_argument(
        "--visible_mask",
        required=True,
        help="Visible modal mask image (same crop, where visible pixels are 255).",
    )
    parser.add_argument("--out_dir", required=True, help="Output directory for reconstructed samples.")
    parser.add_argument("--device", default="cuda:0", help="e.g. cuda:0 or cpu")
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--n_samples", type=int, default=6)
    parser.add_argument("--ddim_steps", type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # pix2gestalt's inference.py uses relative paths like ./ckpt/sam_vit_*.pth, so set CWD.
    os.chdir(args.pix2gestalt_dir)
    sys.path.insert(0, args.pix2gestalt_dir)
    package_root = os.path.join(args.pix2gestalt_dir, "pix2gestalt")
    if os.path.isdir(package_root):
        sys.path.insert(0, package_root)

    from omegaconf import OmegaConf
    import torch
    from pix2gestalt.inference import load_model_from_config, run_inference

    config = OmegaConf.load(args.sd_config)
    device = torch.device(args.device)
    model = load_model_from_config(config, args.model_ckpt, device=device, verbose=False)

    input_image = _read_rgb(args.input_image, size=256)
    visible_mask = _read_gray_mask(args.visible_mask, size=256)

    preds = run_inference(
        input_image=input_image,
        visible_mask=visible_mask,
        model=model,
        guidance_scale=args.guidance_scale,
        n_samples=args.n_samples,
        ddim_steps=args.ddim_steps,
    )

    for i, arr in enumerate(preds):
        out_path = os.path.join(args.out_dir, f"recon_{i:02d}.png")
        Image.fromarray(arr).save(out_path)

    print(f"[ok] saved reconstructions: {args.out_dir}")


if __name__ == "__main__":
    main()
