import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def _load_box(args) -> list[float]:
    if args.manifest_json:
        with open(args.manifest_json) as f:
            manifest = json.load(f)
        if args.box_key not in manifest:
            raise KeyError(
                f"Key {args.box_key!r} not found in manifest {args.manifest_json}"
            )
        box = manifest[args.box_key]
    else:
        box = args.box_xyxy

    if len(box) != 4:
        raise ValueError(f"Expected 4 box values, got {box}")
    return [float(v) for v in box]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a SAM mask from an image and a single box prompt."
    )
    parser.add_argument("--input_image", required=True, help="Input RGB image.")
    parser.add_argument(
        "--sam_ckpt",
        required=True,
        help="Path to a SAM checkpoint, e.g. sam_vit_b.pth.",
    )
    parser.add_argument(
        "--model_type",
        default="vit_b",
        choices=["vit_b", "vit_l", "vit_h"],
        help="SAM backbone type matching --sam_ckpt.",
    )
    parser.add_argument(
        "--box_xyxy",
        nargs=4,
        type=float,
        default=None,
        help="Box prompt as x0 y0 x1 y1. Ignored when --manifest_json is set.",
    )
    parser.add_argument(
        "--manifest_json",
        default=None,
        help="Optional manifest JSON containing a box entry.",
    )
    parser.add_argument(
        "--box_key",
        default="inner_box_xyxy",
        help="Manifest key used when --manifest_json is provided.",
    )
    parser.add_argument("--out_dir", required=True, help="Output directory.")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu.")
    args = parser.parse_args()

    if args.manifest_json is None and args.box_xyxy is None:
        raise ValueError("Provide either --box_xyxy or --manifest_json.")

    os.makedirs(args.out_dir, exist_ok=True)

    from segment_anything import SamPredictor, sam_model_registry
    import torch

    image = np.asarray(Image.open(args.input_image).convert("RGB"))
    box_xyxy = np.array(_load_box(args), dtype=np.float32)

    sam = sam_model_registry[args.model_type](checkpoint=args.sam_ckpt)
    sam.to(device=args.device)
    predictor = SamPredictor(sam)
    predictor.set_image(image)

    masks, scores, _ = predictor.predict(
        box=box_xyxy[None, :],
        multimask_output=True,
    )
    best_idx = int(np.argmax(scores))
    best_mask = masks[best_idx].astype(np.uint8) * 255

    mask_path = os.path.join(args.out_dir, "sam_mask.png")
    overlay_path = os.path.join(args.out_dir, "sam_overlay.png")
    manifest_path = os.path.join(args.out_dir, "manifest.json")

    Image.fromarray(best_mask, mode="L").save(mask_path)

    overlay = Image.fromarray(image).convert("RGBA")
    mask_rgba = Image.new("RGBA", overlay.size, (255, 0, 0, 0))
    mask_rgba.putalpha(Image.fromarray(best_mask, mode="L"))
    overlay = Image.alpha_composite(overlay, mask_rgba)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([tuple(box_xyxy[:2]), tuple(box_xyxy[2:])], outline=(0, 255, 0, 255), width=4)
    overlay.save(overlay_path)

    result = {
        "input_image": os.path.abspath(args.input_image),
        "sam_ckpt": os.path.abspath(args.sam_ckpt),
        "model_type": args.model_type,
        "device": args.device,
        "box_xyxy": [float(v) for v in box_xyxy.tolist()],
        "scores": [float(v) for v in scores.tolist()],
        "selected_index": best_idx,
        "mask_path": mask_path,
        "overlay_path": overlay_path,
    }
    with open(manifest_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
