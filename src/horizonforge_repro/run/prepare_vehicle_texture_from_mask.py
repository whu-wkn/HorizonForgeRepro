import argparse
import json
import os

import numpy as np
from PIL import Image, ImageFilter


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _load_mask(path: str, threshold: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > threshold


def _compute_sample_mask(
    mask: np.ndarray,
    trim_top: float,
    trim_bottom: float,
    trim_side: float,
) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Mask is empty.")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h = max(y1 - y0, 1)
    w = max(x1 - x0, 1)

    sample_mask = mask.copy()
    sample_mask[: y0 + int(round(h * trim_top))] = False
    sample_mask[y0 + int(round(h * trim_bottom)) :] = False
    sample_mask[:, : x0 + int(round(w * trim_side))] = False
    sample_mask[:, x0 + int(round(w * (1.0 - trim_side))) :] = False

    if int(sample_mask.sum()) < 1000:
        sample_mask = mask
    return sample_mask


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a cleaner vehicle texture from an RGB crop and a binary mask."
    )
    parser.add_argument("--input_image", required=True, help="Vehicle crop RGB image.")
    parser.add_argument("--mask_image", required=True, help="Binary vehicle mask image.")
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument(
        "--mask_threshold",
        type=int,
        default=127,
        help="Mask threshold applied to --mask_image.",
    )
    parser.add_argument(
        "--trim_top",
        type=float,
        default=0.15,
        help="Fraction of masked bbox height excluded from the top when estimating fill color.",
    )
    parser.add_argument(
        "--trim_bottom",
        type=float,
        default=0.78,
        help="Fraction of masked bbox height kept before excluding the lower band.",
    )
    parser.add_argument(
        "--trim_side",
        type=float,
        default=0.12,
        help="Fraction of masked bbox width excluded from each side when estimating fill color.",
    )
    parser.add_argument(
        "--blur_radius",
        type=float,
        default=2.0,
        help="Gaussian blur radius used to feather mask boundaries.",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rgb = _load_rgb(args.input_image)
    mask = _load_mask(args.mask_image, threshold=args.mask_threshold)
    sample_mask = _compute_sample_mask(
        mask=mask,
        trim_top=float(args.trim_top),
        trim_bottom=float(args.trim_bottom),
        trim_side=float(args.trim_side),
    )
    fill_rgb = np.median(rgb[sample_mask], axis=0).astype(np.uint8)

    fill_img = np.zeros_like(rgb) + fill_rgb[None, None, :]
    filled_rgb = rgb.copy()
    filled_rgb[~mask] = fill_rgb

    blur_mask = (
        np.asarray(
            Image.fromarray((mask.astype(np.uint8) * 255), mode="L").filter(
                ImageFilter.GaussianBlur(radius=float(args.blur_radius))
            )
        ).astype(np.float32)
        / 255.0
    )
    feathered_rgb = (
        rgb.astype(np.float32) * blur_mask[..., None]
        + fill_img.astype(np.float32) * (1.0 - blur_mask[..., None])
    )
    feathered_rgb = np.clip(feathered_rgb, 0.0, 255.0).astype(np.uint8)

    rgba = np.dstack([rgb, (mask.astype(np.uint8) * 255)])

    filled_path = os.path.join(args.out_dir, "texture_filled_rgb.png")
    feathered_path = os.path.join(args.out_dir, "texture_feathered_rgb.png")
    rgba_path = os.path.join(args.out_dir, "texture_rgba.png")
    manifest_path = os.path.join(args.out_dir, "manifest.json")

    Image.fromarray(filled_rgb, mode="RGB").save(filled_path)
    Image.fromarray(feathered_rgb, mode="RGB").save(feathered_path)
    Image.fromarray(rgba, mode="RGBA").save(rgba_path)

    manifest = {
        "input_image": os.path.abspath(args.input_image),
        "mask_image": os.path.abspath(args.mask_image),
        "fill_rgb": [int(v) for v in fill_rgb.tolist()],
        "mask_pixels": int(mask.sum()),
        "sample_pixels": int(sample_mask.sum()),
        "mask_threshold": int(args.mask_threshold),
        "trim_top": float(args.trim_top),
        "trim_bottom": float(args.trim_bottom),
        "trim_side": float(args.trim_side),
        "blur_radius": float(args.blur_radius),
        "filled_path": filled_path,
        "feathered_path": feathered_path,
        "rgba_path": rgba_path,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
