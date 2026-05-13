import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from horizonforge_repro.run.extract_waymo_instance_crop import (
    _crop_with_padding,
    _load_annotations,
    _select_candidate,
)


def _vehicle_instance_ids(scene_dir: Path) -> list[int]:
    annotations = _load_annotations(str(scene_dir))
    ids = [
        int(instance_id)
        for instance_id, instance in annotations.items()
        if instance.get("class_name") == "Vehicle"
    ]
    return sorted(ids)


def _load_sam_predictor(ckpt: str, model_type: str, device: str):
    from segment_anything import SamPredictor, sam_model_registry
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[model_type](checkpoint=ckpt)
    sam.to(device=device)
    return SamPredictor(sam), device


def _segment_with_sam(predictor, image: Image.Image, box_xyxy: list[float]) -> dict[str, Any]:
    rgb = np.asarray(image.convert("RGB"))
    box = np.array(box_xyxy, dtype=np.float32)
    predictor.set_image(rgb)
    masks, scores, _ = predictor.predict(
        box=box[None, :],
        multimask_output=True,
    )
    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(np.uint8) * 255
    return {
        "mask": mask,
        "scores": [float(v) for v in scores.tolist()],
        "selected_index": best_idx,
    }


def _save_sam_outputs(
    *,
    image: Image.Image,
    mask: np.ndarray,
    box_xyxy: list[float],
    scores: list[float],
    selected_index: int,
    out_dir: Path,
    input_image_path: Path,
    sam_ckpt: str,
    model_type: str,
    device: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / "sam_mask.png"
    overlay_path = out_dir / "sam_overlay.png"
    manifest_path = out_dir / "manifest.json"

    Image.fromarray(mask, mode="L").save(mask_path)
    overlay = image.convert("RGBA")
    mask_rgba = Image.new("RGBA", overlay.size, (255, 0, 0, 0))
    mask_rgba.putalpha(Image.fromarray(mask, mode="L").point(lambda value: int(value * 0.45)))
    overlay = Image.alpha_composite(overlay, mask_rgba)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([tuple(box_xyxy[:2]), tuple(box_xyxy[2:])], outline=(0, 255, 0, 255), width=4)
    overlay.save(overlay_path)

    result = {
        "input_image": str(input_image_path.resolve()),
        "sam_ckpt": str(Path(sam_ckpt).resolve()),
        "model_type": model_type,
        "device": device,
        "box_xyxy": [float(v) for v in box_xyxy],
        "scores": scores,
        "selected_index": selected_index,
        "mask_path": str(mask_path),
        "overlay_path": str(overlay_path),
        "mask_area": int((mask > 0).sum()),
        "mask_area_ratio": float((mask > 0).sum() / max(mask.shape[0] * mask.shape[1], 1)),
    }
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _export_crop(
    *,
    scene_dir: Path,
    out_dir: Path,
    instance_id: int,
    frame_id: Optional[int],
    camera_id: Optional[int],
    crop_padding: float,
    min_clip_ratio: float,
    max_distance: float,
    min_area_ratio: float,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate = _select_candidate(
        scene_dir=str(scene_dir),
        instance_id=instance_id,
        frame_id=frame_id,
        camera_id=camera_id,
        min_clip_ratio=min_clip_ratio,
        max_distance=max_distance,
        min_area_ratio=min_area_ratio,
    )

    image_path = scene_dir / "images" / f"{candidate.frame_id:03d}_{candidate.camera_id}.jpg"
    image = Image.open(image_path).convert("RGB")
    crop, crop_xyxy, inner_box = _crop_with_padding(image, candidate.bbox_xyxy, crop_padding)

    debug_full = image.copy()
    ImageDraw.Draw(debug_full).rectangle(candidate.bbox_xyxy, outline=(0, 255, 0), width=8)
    box_mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(box_mask).rectangle(inner_box, fill=255)

    debug_full_path = out_dir / "frame_with_box.jpg"
    crop_path = out_dir / "crop_rgb.png"
    mask_path = out_dir / "crop_box_mask.png"
    debug_full.save(debug_full_path)
    crop.save(crop_path)
    box_mask.save(mask_path)

    manifest = {
        "scene_dir": str(scene_dir.resolve()),
        "image_path": str(image_path.resolve()),
        "instance_id": candidate.instance_id,
        "frame_id": candidate.frame_id,
        "camera_id": candidate.camera_id,
        "distance": float(candidate.distance),
        "clip_ratio": float(candidate.clip_ratio),
        "projected_bbox_xyxy": [float(v) for v in candidate.bbox_xyxy],
        "crop_xyxy": [int(v) for v in crop_xyxy],
        "inner_box_xyxy": [int(v) for v in inner_box],
        "crop_size": [int(crop.width), int(crop.height)],
        "area": float(candidate.area),
        "edge_margin": float(candidate.edge_margin),
        "debug_full_path": str(debug_full_path),
        "crop_path": str(crop_path),
        "mask_path": str(mask_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _make_contact_sheet(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    image_key: str,
    title: str,
    max_items: int,
    thumb_width: int = 220,
    label_height: int = 42,
) -> None:
    items = [row for row in rows if row.get("status") == "ok" and row.get(image_key)]
    items = sorted(items, key=lambda row: row.get("area", 0.0), reverse=True)[:max_items]
    if not items:
        return

    font = ImageFont.load_default()
    cols = 5
    thumbs = []
    for row in items:
        image = Image.open(row[image_key]).convert("RGB")
        scale = thumb_width / max(image.width, 1)
        thumb_h = max(1, int(round(image.height * scale)))
        thumb = image.resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (thumb_width, thumb_h + label_height), (245, 245, 245))
        tile.paste(thumb, (0, 0))
        draw = ImageDraw.Draw(tile)
        label = (
            f"id={row['instance_id']} f={row.get('frame_id')} cam={row.get('camera_id')}\n"
            f"area={int(row.get('area', 0))} sam={row.get('sam_score', -1):.3f}"
        )
        draw.text((6, thumb_h + 4), label, fill=(0, 0, 0), font=font)
        thumbs.append(tile)

    cell_h = max(tile.height for tile in thumbs)
    rows_count = int(np.ceil(len(thumbs) / cols))
    sheet = Image.new("RGB", (cols * thumb_width, rows_count * cell_h + 32), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), title, fill=(0, 0, 0), font=font)
    for idx, tile in enumerate(thumbs):
        x = (idx % cols) * thumb_width
        y = 32 + (idx // cols) * cell_h
        sheet.paste(tile, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _write_summary(rows: list[dict[str, Any]], out_path: Path) -> None:
    ok_rows = [row for row in rows if row.get("status") == "ok"]
    failed_rows = [row for row in rows if row.get("status") != "ok"]
    lines = [
        f"total_instances\t{len(rows)}",
        f"ok_instances\t{len(ok_rows)}",
        f"failed_instances\t{len(failed_rows)}",
        "",
        "top_candidates_by_projected_area:",
    ]
    for row in sorted(ok_rows, key=lambda item: item.get("area", 0.0), reverse=True)[:30]:
        lines.append(
            "\t".join(
                [
                    f"id={row['instance_id']}",
                    f"frame={row.get('frame_id')}",
                    f"cam={row.get('camera_id')}",
                    f"area={int(row.get('area', 0))}",
                    f"crop={row.get('crop_size')}",
                    f"sam={row.get('sam_score', -1):.4f}",
                    f"mask_ratio={row.get('sam_mask_area_ratio', 0):.4f}",
                ]
            )
        )
    if failed_rows:
        lines.extend(["", "failed_instances:"])
        for row in failed_rows:
            lines.append(f"id={row.get('instance_id')}\t{row.get('error')}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_mesh_generation(args, row: dict[str, Any], mesh_dir: Path) -> dict[str, Any]:
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mesh_filename = f"instance_{row['instance_id']:03d}.glb"
    out_path = mesh_dir / mesh_filename
    if args.skip_existing and out_path.exists():
        return {
            "status": "ok",
            "mesh_path": str(out_path),
            "skipped_existing": True,
        }

    cmd = [
        args.python_bin,
        "-m",
        "horizonforge_repro.run.generate_mesh_with_hunyuan3d",
        "--hunyuan3d_dir",
        args.hunyuan3d_dir,
        "--input_image",
        row["crop_path"],
        "--mask_image",
        row["sam_mask_path"],
        "--out_dir",
        str(mesh_dir),
        "--model_path",
        args.hunyuan_model_path,
        "--subfolder",
        args.hunyuan_subfolder,
        "--variant",
        args.hunyuan_variant,
        "--device",
        args.hunyuan_device,
        "--seed",
        str(args.seed),
        "--num_inference_steps",
        str(args.num_inference_steps),
        "--octree_resolution",
        str(args.octree_resolution),
        "--num_chunks",
        str(args.num_chunks),
        "--mesh_filename",
        mesh_filename,
        "--preprocess_mode",
        args.preprocess_mode,
        "--foreground_scale",
        str(args.foreground_scale),
    ]
    if args.run_texgen:
        cmd.extend(
            [
                "--run_texgen",
                "--texgen_model_path",
                args.texgen_model_path,
                "--texgen_subfolder",
                args.texgen_subfolder,
                "--texgen_device",
                args.texgen_device or args.hunyuan_device,
            ]
        )
    if args.run_rembg:
        cmd.append("--run_rembg")

    env = os.environ.copy()
    env["PYTHONPATH"] = args.src_dir + os.pathsep + env.get("PYTHONPATH", "")
    env["HF_HUB_DISABLE_XET"] = "1"
    print(f"[mesh] instance {row['instance_id']}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path = mesh_dir / "mesh_generation.log"
    log_path.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        return {
            "status": "error",
            "returncode": proc.returncode,
            "log_path": str(log_path),
            "error": proc.stdout[-2000:],
        }
    return {
        "status": "ok",
        "mesh_path": str(out_path),
        "log_path": str(log_path),
        "skipped_existing": False,
    }


def _parse_instance_ids(value: Optional[str]) -> Optional[list[int]]:
    if value is None or value.strip() == "":
        return None
    result = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        result.append(int(item))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a per-vehicle crop/SAM/mesh asset bank for a processed Waymo scene."
    )
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--instance_ids", default=None, help="Optional comma-separated instance ids.")
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--frame_id", type=int, default=None)
    parser.add_argument("--camera_id", type=int, default=None)
    parser.add_argument("--crop_padding", type=float, default=0.12)
    parser.add_argument("--min_clip_ratio", type=float, default=0.9)
    parser.add_argument("--max_distance", type=float, default=35.0)
    parser.add_argument("--min_area_ratio", type=float, default=0.03**2)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--skip_sam", action="store_true")
    parser.add_argument("--sam_ckpt", default="")
    parser.add_argument("--sam_model_type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--sam_device", default="auto")
    parser.add_argument("--contact_sheet_limit", type=int, default=60)

    parser.add_argument("--generate_mesh", action="store_true")
    parser.add_argument("--mesh_limit", type=int, default=0, help="0 means all ok candidates when --generate_mesh is set.")
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--src_dir", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--hunyuan3d_dir", default="")
    parser.add_argument("--hunyuan_model_path", default="tencent/Hunyuan3D-2")
    parser.add_argument("--hunyuan_subfolder", default="hunyuan3d-dit-v2-0")
    parser.add_argument("--hunyuan_variant", default="fp16")
    parser.add_argument("--hunyuan_device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--octree_resolution", type=int, default=380)
    parser.add_argument("--num_chunks", type=int, default=20000)
    parser.add_argument("--preprocess_mode", default="square_foreground", choices=["none", "square_foreground"])
    parser.add_argument("--foreground_scale", type=float, default=0.82)
    parser.add_argument("--run_rembg", action="store_true")
    parser.add_argument("--run_texgen", action="store_true")
    parser.add_argument("--texgen_model_path", default="tencent/Hunyuan3D-2")
    parser.add_argument("--texgen_subfolder", default="hunyuan3d-paint-v2-0")
    parser.add_argument("--texgen_device", default="")
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.hunyuan3d_dir:
        args.hunyuan3d_dir = str((Path(__file__).resolve().parents[3] / "third_party" / "Hunyuan3D-2").resolve())

    requested_ids = _parse_instance_ids(args.instance_ids)
    instance_ids = requested_ids if requested_ids is not None else _vehicle_instance_ids(scene_dir)
    if args.max_instances is not None:
        instance_ids = instance_ids[: args.max_instances]

    sam_predictor = None
    sam_device = args.sam_device
    if not args.skip_sam:
        if not args.sam_ckpt:
            raise ValueError("--sam_ckpt is required unless --skip_sam is set.")
        print(f"[sam] loading SAM {args.sam_model_type} from {args.sam_ckpt}", flush=True)
        sam_predictor, sam_device = _load_sam_predictor(args.sam_ckpt, args.sam_model_type, args.sam_device)
        print(f"[sam] loaded on {sam_device}", flush=True)

    rows: list[dict[str, Any]] = []
    for order_idx, instance_id in enumerate(instance_ids, start=1):
        instance_dir = out_dir / f"instance_{instance_id:03d}"
        crop_dir = instance_dir / "crop"
        sam_dir = instance_dir / "sam"
        row_path = instance_dir / "asset_record.json"
        print(f"[{order_idx}/{len(instance_ids)}] instance {instance_id}: start", flush=True)
        try:
            if args.skip_existing and row_path.exists():
                row = json.loads(row_path.read_text(encoding="utf-8"))
                rows.append(row)
                print(f"[{order_idx}/{len(instance_ids)}] instance {instance_id}: reuse {row.get('status')}", flush=True)
                continue

            crop_manifest = _export_crop(
                scene_dir=scene_dir,
                out_dir=crop_dir,
                instance_id=instance_id,
                frame_id=args.frame_id,
                camera_id=args.camera_id,
                crop_padding=args.crop_padding,
                min_clip_ratio=args.min_clip_ratio,
                max_distance=args.max_distance,
                min_area_ratio=args.min_area_ratio,
            )

            row = {
                "status": "ok",
                "instance_id": instance_id,
                "instance_dir": str(instance_dir),
                "crop_dir": str(crop_dir),
                "sam_dir": str(sam_dir),
                **{
                    key: crop_manifest[key]
                    for key in [
                        "frame_id",
                        "camera_id",
                        "distance",
                        "clip_ratio",
                        "projected_bbox_xyxy",
                        "crop_xyxy",
                        "inner_box_xyxy",
                        "crop_size",
                        "area",
                        "edge_margin",
                        "image_path",
                        "debug_full_path",
                        "crop_path",
                        "mask_path",
                    ]
                },
            }

            if args.skip_sam:
                row["sam_mask_path"] = row["mask_path"]
                row["sam_overlay_path"] = row["debug_full_path"]
                row["sam_score"] = -1.0
                row["sam_mask_area_ratio"] = None
            else:
                crop_image = Image.open(row["crop_path"]).convert("RGB")
                sam_result = _segment_with_sam(
                    sam_predictor,
                    crop_image,
                    [float(v) for v in row["inner_box_xyxy"]],
                )
                sam_manifest = _save_sam_outputs(
                    image=crop_image,
                    mask=sam_result["mask"],
                    box_xyxy=[float(v) for v in row["inner_box_xyxy"]],
                    scores=sam_result["scores"],
                    selected_index=sam_result["selected_index"],
                    out_dir=sam_dir,
                    input_image_path=Path(row["crop_path"]),
                    sam_ckpt=args.sam_ckpt,
                    model_type=args.sam_model_type,
                    device=sam_device,
                )
                row["sam_mask_path"] = sam_manifest["mask_path"]
                row["sam_overlay_path"] = sam_manifest["overlay_path"]
                row["sam_scores"] = sam_manifest["scores"]
                row["sam_score"] = float(sam_manifest["scores"][sam_manifest["selected_index"]])
                row["sam_mask_area"] = int(sam_manifest["mask_area"])
                row["sam_mask_area_ratio"] = float(sam_manifest["mask_area_ratio"])

            row_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
            rows.append(row)
            print(
                f"[{order_idx}/{len(instance_ids)}] instance {instance_id}: ok "
                f"frame={row['frame_id']} cam={row['camera_id']} "
                f"area={int(row['area'])} sam={row.get('sam_score', -1):.3f}",
                flush=True,
            )
        except Exception as exc:
            row = {
                "status": "error",
                "instance_id": instance_id,
                "instance_dir": str(instance_dir),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            instance_dir.mkdir(parents=True, exist_ok=True)
            row_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
            rows.append(row)
            print(f"[{order_idx}/{len(instance_ids)}] instance {instance_id}: error {type(exc).__name__}: {exc}", flush=True)

        (out_dir / "asset_bank_index.partial.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    ok_rows = [row for row in rows if row.get("status") == "ok"]
    mesh_rows = sorted(ok_rows, key=lambda row: row.get("area", 0.0), reverse=True)
    if args.generate_mesh:
        limit = len(mesh_rows) if args.mesh_limit == 0 else min(args.mesh_limit, len(mesh_rows))
        print(f"[mesh] generating {limit}/{len(mesh_rows)} meshes", flush=True)
        for idx, row in enumerate(mesh_rows[:limit], start=1):
            print(f"[mesh {idx}/{limit}] instance {row['instance_id']}", flush=True)
            mesh_result = _run_mesh_generation(args, row, Path(row["instance_dir"]) / "mesh")
            row["mesh_generation"] = mesh_result
            (Path(row["instance_dir"]) / "asset_record.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    index = {
        "scene_dir": str(scene_dir),
        "out_dir": str(out_dir),
        "count": len(rows),
        "ok_count": len([row for row in rows if row.get("status") == "ok"]),
        "error_count": len([row for row in rows if row.get("status") != "ok"]),
        "rows": rows,
    }
    (out_dir / "asset_bank_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    _write_summary(rows, out_dir / "asset_bank_summary.txt")
    _make_contact_sheet(
        rows,
        out_dir / "contact_sheet_crops.jpg",
        image_key="crop_path",
        title="Scene vehicle crops sorted by projected area",
        max_items=args.contact_sheet_limit,
    )
    _make_contact_sheet(
        rows,
        out_dir / "contact_sheet_sam_overlays.jpg",
        image_key="sam_overlay_path",
        title="Scene vehicle SAM overlays sorted by projected area",
        max_items=args.contact_sheet_limit,
    )
    print(f"[ok] wrote {out_dir / 'asset_bank_index.json'}", flush=True)
    print(f"[ok] wrote {out_dir / 'asset_bank_summary.txt'}", flush=True)


if __name__ == "__main__":
    main()
