import argparse
import json
import os
import sys

import numpy as np

from horizonforge_repro.run.generate_mesh_with_hunyuan3d import (
    _collect_input_silhouette,
    _detect_hunyuan_repo_flavor,
    _ensure_torch_accelerator_shims,
    _input_image_info,
    _load_image_rgba,
    _maybe_remove_background,
    _mesh_input_silhouette_alignment,
    _mesh_quality_flags,
    _mesh_stats,
    _prepare_input_image,
    _rasterize_vertex_projection,
    _resolve_texgen_model_path,
    _resolve_variant,
    _run_shape_generation_once,
    _save_bool_mask,
    _simulate_encoder_center_crop,
)


def _load_views_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "views" in data and isinstance(data["views"], dict):
        data = data["views"]
    if not isinstance(data, dict):
        raise ValueError("views json must be a dict or contain a top-level 'views' dict")

    result = {}
    for view_tag, spec in data.items():
        if isinstance(spec, str):
            result[view_tag] = {"image": spec, "mask": None}
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid view spec for {view_tag}: expected path string or object")
        image_path = spec.get("crop_path") or spec.get("image") or spec.get("image_path")
        mask_path = spec.get("mask") or spec.get("mask_path")
        if not image_path:
            raise ValueError(f"View {view_tag} is missing image/crop_path")
        result[view_tag] = {"image": image_path, "mask": mask_path}
    return result


def _multiview_alignment(vertices: np.ndarray, normalized_masks: dict[str, np.ndarray]) -> dict:
    per_view = {}
    best_view = None
    best_iou = -1.0
    for view_tag, ref_mask in normalized_masks.items():
        score = _mesh_input_silhouette_alignment(vertices, ref_mask)
        per_view[view_tag] = score
        if score["best_iou"] > best_iou:
            best_iou = score["best_iou"]
            best_view = view_tag
    return {
        "best_view": best_view,
        "best_iou": float(best_iou),
        "per_view": per_view,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a mesh from multiview images with Hunyuan3D-2mv."
    )
    parser.add_argument("--hunyuan3d_dir", required=True)
    parser.add_argument("--views_json", required=True, help="JSON manifest mapping view tags to images.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model_path", default="tencent/Hunyuan3D-2mv")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-mv")
    parser.add_argument("--variant", default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--octree_resolution", type=int, default=380)
    parser.add_argument("--num_chunks", type=int, default=20000)
    parser.add_argument("--output_type", default="trimesh")
    parser.add_argument("--run_rembg", action="store_true")
    parser.add_argument("--run_texgen", action="store_true")
    parser.add_argument("--texgen_model_path", default="tencent/Hunyuan3D-2")
    parser.add_argument("--texgen_subfolder", default="hunyuan3d-paint-v2-0")
    parser.add_argument("--texgen_device", default=None)
    parser.add_argument("--texgen_reference_view", default="front")
    parser.add_argument("--mesh_filename", default="mesh_mv.glb")
    parser.add_argument(
        "--preprocess_mode",
        default="square_foreground",
        choices=["none", "square_foreground"],
    )
    parser.add_argument("--foreground_scale", type=float, default=0.95)
    parser.add_argument("--alpha_threshold", type=int, default=8)
    args = parser.parse_args()

    args.variant = _resolve_variant(args.model_path, args.subfolder, args.variant)
    os.makedirs(args.out_dir, exist_ok=True)

    hunyuan_root = os.path.abspath(args.hunyuan3d_dir)
    if not os.path.isdir(hunyuan_root):
        raise FileNotFoundError(f"Hunyuan3D directory not found: {hunyuan_root}")
    args.repo_flavor = _detect_hunyuan_repo_flavor(hunyuan_root)
    sys.path.insert(0, hunyuan_root)
    if args.repo_flavor == "hunyuan3d_2_1":
        sys.path.insert(0, os.path.join(hunyuan_root, "hy3dshape"))
        sys.path.insert(0, os.path.join(hunyuan_root, "hy3dpaint"))
    torch = _ensure_torch_accelerator_shims()

    views = _load_views_json(args.views_json)
    if not views:
        raise ValueError("No views were loaded from views_json")

    processed_images = {}
    per_view_info = {}
    per_view_normalized_masks = {}
    views_dir = os.path.join(args.out_dir, "views")
    os.makedirs(views_dir, exist_ok=True)

    for view_tag, spec in views.items():
        raw_image = _load_image_rgba(spec["image"], spec.get("mask"))
        raw_image.save(os.path.join(views_dir, f"{view_tag}_raw_rgba.png"))
        _simulate_encoder_center_crop(raw_image).save(
            os.path.join(views_dir, f"{view_tag}_encoder_view_raw.png")
        )
        image = _maybe_remove_background(raw_image, args.run_rembg)
        preprocessed_image, preprocess_info = _prepare_input_image(
            image,
            preprocess_mode=args.preprocess_mode,
            foreground_scale=args.foreground_scale,
            alpha_threshold=args.alpha_threshold,
        )
        preprocessed_image.save(os.path.join(views_dir, f"{view_tag}_rgba.png"))
        _simulate_encoder_center_crop(preprocessed_image).save(
            os.path.join(views_dir, f"{view_tag}_encoder_view_preprocessed.png")
        )
        silhouette = _collect_input_silhouette(
            preprocessed_image,
            alpha_threshold=args.alpha_threshold,
        )
        _save_bool_mask(
            silhouette["normalized_mask"],
            os.path.join(views_dir, f"{view_tag}_input_silhouette.png"),
        )
        processed_images[view_tag] = preprocessed_image
        per_view_normalized_masks[view_tag] = silhouette["normalized_mask"]
        per_view_info[view_tag] = {
            "source": spec,
            "preprocess": preprocess_info,
            "input_image": _input_image_info(
                preprocessed_image,
                args.run_rembg,
                alpha_threshold=args.alpha_threshold,
            ),
            "input_silhouette": {
                "quality": silhouette["quality"],
                "normalized_quality": silhouette["normalized_quality"],
            },
        }

    with open(os.path.join(args.out_dir, "load_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "repo_flavor": args.repo_flavor,
                "views_json": os.path.abspath(args.views_json),
                "model_path": args.model_path,
                "subfolder": args.subfolder,
                "variant": args.variant,
                "views": per_view_info,
            },
            f,
            indent=2,
        )

    mesh, extra_vae_info = _run_shape_generation_once(
        image=processed_images,
        torch=torch,
        args=args,
        extra_vae_model_path=None,
        extra_vae_subfolder=None,
        extra_vae_variant=None,
    )
    if mesh is None:
        raise RuntimeError("Hunyuan3D multiview shape generation returned None")

    shape_only_path = os.path.join(args.out_dir, f"shape_only_{args.mesh_filename}")
    mesh.export(shape_only_path)

    shape_stats = _mesh_stats(mesh)
    vertices_np = np.asarray(mesh.vertices)
    shape_stats["input_silhouette_alignment"] = _multiview_alignment(
        vertices_np,
        per_view_normalized_masks,
    )
    for plane_name, (axis_a, axis_b) in {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}.items():
        proj_mask = _rasterize_vertex_projection(vertices_np, axis_a, axis_b)
        _save_bool_mask(
            proj_mask,
            os.path.join(args.out_dir, f"shape_proj_{plane_name}.png"),
        )
    shape_quality_flags = _mesh_quality_flags(shape_stats)

    texgen_info = {
        "enabled": bool(args.run_texgen),
        "model_path": None,
        "subfolder": None,
        "device": None,
        "reference_view": None,
    }
    if args.run_texgen:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        texgen_model_path = _resolve_texgen_model_path(args.model_path, args.texgen_model_path)
        texgen_device = args.texgen_device or args.device
        texgen_reference_view = args.texgen_reference_view
        if texgen_reference_view not in processed_images:
            texgen_reference_view = next(iter(processed_images))
        pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(
            texgen_model_path,
            subfolder=args.texgen_subfolder,
        )
        if hasattr(pipeline_texgen, "to"):
            pipeline_texgen.to(texgen_device)
        mesh = pipeline_texgen(mesh, image=processed_images[texgen_reference_view])
        texgen_info = {
            "enabled": True,
            "model_path": texgen_model_path,
            "subfolder": args.texgen_subfolder,
            "device": texgen_device,
            "reference_view": texgen_reference_view,
        }

    out_path = os.path.join(args.out_dir, args.mesh_filename)
    mesh.export(out_path)
    final_stats = _mesh_stats(mesh)
    final_stats["input_silhouette_alignment"] = _multiview_alignment(
        np.asarray(mesh.vertices),
        per_view_normalized_masks,
    )
    final_quality_flags = _mesh_quality_flags(final_stats)

    with open(os.path.join(args.out_dir, "load_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "repo_flavor": args.repo_flavor,
                "views_json": os.path.abspath(args.views_json),
                "model_path": args.model_path,
                "subfolder": args.subfolder,
                "variant": args.variant,
                "extra_vae": extra_vae_info,
                "views": per_view_info,
                "shape_only_path": shape_only_path,
                "shape_only_stats": shape_stats,
                "shape_only_quality_flags": shape_quality_flags,
                "texgen": texgen_info,
                "final_mesh_stats": final_stats,
                "final_mesh_quality_flags": final_quality_flags,
            },
            f,
            indent=2,
        )

    print(f"[ok] saved multiview mesh: {out_path}")


if __name__ == "__main__":
    main()
