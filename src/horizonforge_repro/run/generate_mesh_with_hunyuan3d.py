import argparse
import json
import os
import sys
import types
from math import pi
from typing import Optional

import numpy as np
from PIL import Image


def _ensure_torch_accelerator_shims():
    import torch

    if not hasattr(torch, "xpu"):
        torch.xpu = types.SimpleNamespace(
            empty_cache=lambda: None,
            device_count=lambda: 0,
            manual_seed=lambda seed: None,
            is_available=lambda: False,
            current_device=lambda: 0,
            get_device_properties=lambda idx: None,
            get_device_capability=lambda: {"architecture": ""},
            reset_peak_memory_stats=lambda *args, **kwargs: None,
            reset_max_memory_allocated=lambda *args, **kwargs: None,
            max_memory_allocated=lambda *args, **kwargs: 0,
            synchronize=lambda *args, **kwargs: None,
        )

    if not hasattr(torch, "mps"):
        torch.mps = types.SimpleNamespace(
            empty_cache=lambda: None,
            manual_seed=lambda seed: None,
        )

    if not hasattr(torch, "backends"):
        torch.backends = types.SimpleNamespace()
    if not hasattr(torch.backends, "mps"):
        torch.backends.mps = types.SimpleNamespace(is_available=lambda: False)

    if not hasattr(torch.nn, "RMSNorm"):
        class _RMSNorm(torch.nn.Module):
            def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True, device=None, dtype=None):
                super().__init__()
                if isinstance(normalized_shape, int):
                    normalized_shape = (normalized_shape,)
                self.normalized_shape = tuple(normalized_shape)
                self.eps = eps
                self.elementwise_affine = elementwise_affine
                if elementwise_affine:
                    self.weight = torch.nn.Parameter(
                        torch.ones(self.normalized_shape, device=device, dtype=dtype)
                    )
                else:
                    self.register_parameter("weight", None)

            def forward(self, hidden_states):
                input_dtype = hidden_states.dtype
                hidden_states = hidden_states.float()
                variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
                hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
                if self.weight is not None:
                    hidden_states = hidden_states * self.weight
                return hidden_states.to(input_dtype)

        torch.nn.RMSNorm = _RMSNorm

    return torch


def _load_image_rgba(input_image: str, mask_image: Optional[str]) -> Image.Image:
    image = Image.open(input_image)
    if mask_image is None:
        return image.convert("RGBA")

    rgba = image.convert("RGBA")
    alpha = Image.open(mask_image).convert("L")
    if rgba.size != alpha.size:
        raise ValueError(
            f"Image/mask size mismatch: image={rgba.size} mask={alpha.size}"
        )
    rgba.putalpha(alpha)
    return rgba


def _pil_resample():
    return Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


def _alpha_bbox(image: Image.Image, alpha_threshold: int = 8) -> Optional[list[int]]:
    if "A" not in image.mode:
        return None
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.nonzero(alpha > alpha_threshold)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _composite_on_white(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def _save_bool_mask(mask: np.ndarray, path: str) -> None:
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L").save(path)


def _simulate_encoder_center_crop(image: Image.Image, image_size: int = 224) -> Image.Image:
    rgba = image.convert("RGBA")
    width, height = rgba.size
    if width == 0 or height == 0:
        raise ValueError(f"Invalid image size: {rgba.size}")
    scale = image_size / min(width, height)
    resized = rgba.resize(
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        _pil_resample(),
    )
    left = max(0, (resized.width - image_size) // 2)
    top = max(0, (resized.height - image_size) // 2)
    cropped = resized.crop((left, top, left + image_size, top + image_size))
    return _composite_on_white(cropped)


def _square_foreground_canvas(
    image: Image.Image,
    *,
    foreground_scale: float,
    alpha_threshold: int,
) -> tuple[Image.Image, dict]:
    rgba = image.convert("RGBA")
    bbox = _alpha_bbox(rgba, alpha_threshold=alpha_threshold)
    if bbox is None:
        return rgba, {
            "applied": False,
            "reason": "no_foreground_alpha_bbox",
        }

    x0, y0, x1, y1 = bbox
    crop = rgba.crop((x0, y0, x1, y1))
    box_w = max(1, x1 - x0)
    box_h = max(1, y1 - y0)
    target_side = int(np.ceil(max(box_w, box_h) / max(foreground_scale, 1e-3)))
    target_side = max(target_side, box_w, box_h)
    canvas = Image.new("RGBA", (target_side, target_side), (255, 255, 255, 0))
    offset_x = (target_side - box_w) // 2
    offset_y = (target_side - box_h) // 2
    canvas.paste(crop, (offset_x, offset_y), mask=crop.getchannel("A"))
    return canvas, {
        "applied": True,
        "mode": "square_foreground",
        "alpha_bbox_xyxy": [x0, y0, x1, y1],
        "alpha_bbox_wh": [box_w, box_h],
        "foreground_scale": float(foreground_scale),
        "square_side": int(target_side),
        "paste_offset_xy": [int(offset_x), int(offset_y)],
    }


def _prepare_input_image(
    image: Image.Image,
    *,
    preprocess_mode: str,
    foreground_scale: float,
    alpha_threshold: int,
) -> tuple[Image.Image, dict]:
    if preprocess_mode == "none":
        return image, {
            "mode": "none",
            "applied": False,
        }
    if preprocess_mode == "square_foreground":
        return _square_foreground_canvas(
            image,
            foreground_scale=foreground_scale,
            alpha_threshold=alpha_threshold,
        )
    raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")


def _maybe_remove_background(image: Image.Image, run_rembg: bool) -> Image.Image:
    if not run_rembg:
        return image

    try:
        from hy3dgen.rembg import BackgroundRemover
    except ModuleNotFoundError as exc:
        try:
            from hy3dshape.rembg import BackgroundRemover
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "BackgroundRemover is unavailable in the selected Hunyuan repo/environment. "
                "Install the required rembg dependencies or disable --run_rembg."
            ) from exc

    remover = BackgroundRemover()
    return remover(image)


def _maybe_load_extra_vae(
    pipeline,
    model_path: str,
    subfolder: str,
    variant: str,
    extra_vae_model_path: Optional[str],
    extra_vae_subfolder: Optional[str],
    extra_vae_variant: Optional[str],
) -> dict:
    target_model_path = extra_vae_model_path
    target_subfolder = extra_vae_subfolder
    target_variant = extra_vae_variant or variant

    if target_model_path is None and target_subfolder is None:
        return {
            "loaded": False,
            "reason": "no_extra_vae_requested",
        }

    if target_model_path is None:
        target_model_path = model_path
    if target_subfolder is None:
        raise ValueError(
            "extra_vae_subfolder must be provided when extra_vae_model_path is set."
        )

    from hy3dgen.shapegen.utils import smart_load_model
    import safetensors.torch

    _, ckpt_path = smart_load_model(
        target_model_path,
        target_subfolder,
        True,
        target_variant,
    )
    state_dict = safetensors.torch.load_file(ckpt_path, device="cpu")
    missing, unexpected = pipeline.vae.load_state_dict(state_dict, strict=False)
    return {
        "loaded": True,
        "model_path": target_model_path,
        "subfolder": target_subfolder,
        "variant": target_variant,
        "ckpt_path": ckpt_path,
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "missing_preview": list(missing[:20]),
        "unexpected_preview": list(unexpected[:20]),
    }


def _resolve_texgen_model_path(model_path: str, texgen_model_path: Optional[str]) -> str:
    if texgen_model_path:
        return texgen_model_path
    if model_path == "tencent/Hunyuan3D-2mini":
        return "tencent/Hunyuan3D-2"
    return model_path


def _default_extra_vae_for_model(model_path: str, subfolder: str) -> Optional[dict]:
    if (
        model_path == "tencent/Hunyuan3D-2mini"
        and subfolder == "hunyuan3d-dit-v2-mini"
    ):
        return {
            "model_path": model_path,
            "subfolder": "hunyuan3d-vae-v2-mini",
            "variant": None,
        }
    return None


def _mesh_stats(mesh) -> dict:
    stats = {
        "type": type(mesh).__name__,
        "has_export": hasattr(mesh, "export"),
    }
    vertices = getattr(mesh, "vertices", None)
    faces = getattr(mesh, "faces", None)
    extents = getattr(mesh, "extents", None)
    if vertices is not None:
        stats["vertices"] = int(len(vertices))
    if faces is not None:
        stats["faces"] = int(len(faces))
    if extents is not None:
        extents = [float(x) for x in extents]
        stats["extents"] = extents
        if extents and max(extents) > 0:
            stats["extent_minmax_ratio"] = float(min(extents) / max(extents))
            stats["extent_sorted_desc"] = sorted(extents, reverse=True)
    if vertices is not None and len(vertices) > 0:
        stats["projection_quality"] = _mesh_projection_quality(np.asarray(vertices))

    visual = getattr(mesh, "visual", None)
    if visual is not None:
        stats["visual"] = type(visual).__name__
        uv = getattr(visual, "uv", None)
        stats["has_uv"] = uv is not None
        material = getattr(visual, "material", None)
        if material is not None:
            stats["material"] = type(material).__name__
        vertex_colors = getattr(visual, "vertex_colors", None)
        if vertex_colors is not None and len(vertex_colors) > 0:
            rgb = vertex_colors[:, :3]
            channel_means = [float(x) for x in rgb.mean(axis=0)]
            channel_stds = [float(x) for x in rgb.std(axis=0)]
            stats["vertex_color_mean"] = channel_means
            stats["vertex_color_std"] = channel_stds
            stats["vertex_color_is_constant"] = bool(
                max(channel_stds) < 1e-6 if channel_stds else True
            )
    return stats


def _connected_components_8(mask: np.ndarray) -> tuple[int, int]:
    visited = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    component_count = 0
    largest_area = 0

    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        component_count += 1
        stack = [(y0, x0)]
        visited[y0, x0] = True
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            y_min = max(0, y - 1)
            y_max = min(height, y + 2)
            x_min = max(0, x - 1)
            x_max = min(width, x + 2)
            for ny in range(y_min, y_max):
                for nx in range(x_min, x_max):
                    if not visited[ny, nx] and mask[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        largest_area = max(largest_area, area)
    return component_count, largest_area


def _mask_boundary_pixels(mask: np.ndarray) -> int:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    interior = (
        center
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    boundary = center & (~interior)
    return int(boundary.sum())


def _mask_quality(mask: np.ndarray) -> dict:
    occupied = int(mask.sum())
    stats = {
        "occupied_pixels": occupied,
    }
    if occupied <= 0:
        stats.update(
            {
                "component_count": 0,
                "largest_component_ratio": 0.0,
            }
        )
        return stats

    component_count, largest_area = _connected_components_8(mask)
    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bbox_area = max(1, (x1 - x0) * (y1 - y0))
    perimeter = _mask_boundary_pixels(mask)

    stats.update(
        {
            "component_count": int(component_count),
            "largest_component_ratio": float(largest_area / max(occupied, 1)),
            "bbox_xyxy": [x0, y0, x1, y1],
            "bbox_wh": [x1 - x0, y1 - y0],
            "bbox_fill_ratio": float(occupied / bbox_area),
            "boundary_pixels": int(perimeter),
            "compactness": float((perimeter**2) / max(4.0 * pi * occupied, 1e-6)),
        }
    )
    return stats


def _normalize_mask_to_canvas(
    mask: np.ndarray,
    image_size: int = 256,
    pad: int = 8,
) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    canvas = np.zeros((image_size, image_size), dtype=bool)
    if len(xs) == 0 or len(ys) == 0:
        return canvas

    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    crop = mask[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape
    scale = min(
        (image_size - 2 * pad) / max(crop_w, 1),
        (image_size - 2 * pad) / max(crop_h, 1),
    )
    target_w = max(1, int(round(crop_w * scale)))
    target_h = max(1, int(round(crop_h * scale)))
    resized = Image.fromarray(np.where(crop, 255, 0).astype(np.uint8), mode="L").resize(
        (target_w, target_h), _pil_resample()
    )
    resized_mask = np.asarray(resized) > 127
    off_x = (image_size - target_w) // 2
    off_y = (image_size - target_h) // 2
    canvas[off_y : off_y + target_h, off_x : off_x + target_w] = resized_mask
    return canvas


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(inter / max(union, 1))


def _best_flip_iou(ref_mask: np.ndarray, cand_mask: np.ndarray) -> dict:
    variants = {
        "none": cand_mask,
        "flip_lr": np.fliplr(cand_mask),
        "flip_ud": np.flipud(cand_mask),
        "flip_both": np.flipud(np.fliplr(cand_mask)),
        "transpose": cand_mask.T,
        "transpose_flip_lr": np.fliplr(cand_mask.T),
        "transpose_flip_ud": np.flipud(cand_mask.T),
        "transpose_flip_both": np.flipud(np.fliplr(cand_mask.T)),
    }
    best_name = "none"
    best_iou = -1.0
    for name, variant_mask in variants.items():
        iou = _mask_iou(ref_mask, variant_mask)
        if iou > best_iou:
            best_iou = iou
            best_name = name
    return {
        "iou": float(best_iou),
        "flip": best_name,
    }


def _rasterize_vertex_projection(
    vertices: np.ndarray,
    axis_a: int,
    axis_b: int,
    image_size: int = 256,
    pad: int = 8,
) -> np.ndarray:
    pts = vertices[:, [axis_a, axis_b]].astype(np.float64)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = np.maximum(maxs - mins, 1e-6)
    scale = min((image_size - 2 * pad) / span[0], (image_size - 2 * pad) / span[1])
    norm = (pts - mins) * scale
    px = np.clip(np.round(pad + norm[:, 0]).astype(np.int64), 0, image_size - 1)
    py = np.clip(np.round(image_size - (pad + norm[:, 1])).astype(np.int64), 0, image_size - 1)

    mask = np.zeros((image_size, image_size), dtype=bool)
    mask[py, px] = True

    # Small dilation makes sparse vertex-only projections more shape-like.
    dilated = mask.copy()
    for _ in range(2):
        padded = np.pad(dilated, 1, mode="constant", constant_values=False)
        dilated = (
            padded[:-2, :-2]
            | padded[:-2, 1:-1]
            | padded[:-2, 2:]
            | padded[1:-1, :-2]
            | padded[1:-1, 1:-1]
            | padded[1:-1, 2:]
            | padded[2:, :-2]
            | padded[2:, 1:-1]
            | padded[2:, 2:]
        )
    return dilated


def _mesh_projection_quality(vertices: np.ndarray) -> dict:
    planes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    quality = {}
    for name, (axis_a, axis_b) in planes.items():
        mask = _rasterize_vertex_projection(vertices, axis_a, axis_b)
        occupied = int(mask.sum())
        component_count, largest_area = _connected_components_8(mask)
        quality[name] = {
            "occupied_pixels": occupied,
            "component_count": component_count,
            "largest_component_ratio": float(largest_area / max(occupied, 1)),
        }
    return quality


def _mesh_input_silhouette_alignment(vertices: np.ndarray, ref_mask: np.ndarray) -> dict:
    planes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    scores = {}
    best_plane = None
    best_iou = -1.0
    for name, (axis_a, axis_b) in planes.items():
        proj_mask = _rasterize_vertex_projection(
            vertices,
            axis_a,
            axis_b,
            image_size=ref_mask.shape[0],
        )
        score = _best_flip_iou(ref_mask, proj_mask)
        scores[name] = score
        if score["iou"] > best_iou:
            best_iou = score["iou"]
            best_plane = name
    return {
        "best_plane": best_plane,
        "best_iou": float(best_iou),
        "per_plane": scores,
    }


def _mesh_quality_flags(mesh_stats: dict) -> dict:
    flags = {}
    extent_ratio = mesh_stats.get("extent_minmax_ratio")
    if extent_ratio is not None:
        flags["near_isotropic_shape"] = bool(extent_ratio > 0.9)
    if mesh_stats.get("visual") == "ColorVisuals":
        flags["missing_uv_texture"] = True
        if mesh_stats.get("vertex_color_is_constant"):
            flags["constant_vertex_color"] = True
    else:
        flags["missing_uv_texture"] = False
    projection_quality = mesh_stats.get("projection_quality", {})
    if projection_quality:
        fragmented_planes = []
        for plane, plane_stats in projection_quality.items():
            if (
                plane_stats.get("component_count", 0) > 6
                and plane_stats.get("largest_component_ratio", 1.0) < 0.55
            ):
                fragmented_planes.append(plane)
        if fragmented_planes:
            flags["fragmented_projection"] = True
            flags["fragmented_projection_planes"] = fragmented_planes
    silhouette_alignment = mesh_stats.get("input_silhouette_alignment")
    if silhouette_alignment and silhouette_alignment.get("best_iou", 1.0) < 0.22:
        flags["weak_input_silhouette_alignment"] = True
    return flags


def _input_image_info(image: Image.Image, run_rembg: bool, alpha_threshold: int = 8) -> dict:
    info = {
        "mode": image.mode,
        "size": list(image.size),
        "run_rembg": bool(run_rembg),
        "has_alpha": "A" in image.mode,
    }
    if "A" in image.mode:
        alpha = image.getchannel("A")
        alpha_min, alpha_max = alpha.getextrema()
        info["alpha_min"] = int(alpha_min)
        info["alpha_max"] = int(alpha_max)
        info["alpha_is_opaque"] = bool(alpha_min == 255 and alpha_max == 255)
    else:
        info["alpha_is_opaque"] = True
    info["recommend_foreground_matte"] = bool(
        not run_rembg and info["alpha_is_opaque"]
    )
    bbox = _alpha_bbox(image, alpha_threshold=alpha_threshold)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        info["alpha_bbox_xyxy"] = bbox
        info["alpha_bbox_wh"] = [x1 - x0, y1 - y0]
        width, height = image.size
        info["alpha_bbox_ratio_vs_image"] = [
            float((x1 - x0) / max(width, 1)),
            float((y1 - y0) / max(height, 1)),
        ]
        alpha = np.asarray(image.getchannel("A"))
        info["alpha_mask_quality"] = _mask_quality(alpha > alpha_threshold)
    return info


def _collect_input_silhouette(
    image: Image.Image,
    *,
    alpha_threshold: int,
    image_size: int = 256,
) -> dict:
    if "A" not in image.mode:
        raw_mask = np.ones((image.height, image.width), dtype=bool)
    else:
        raw_mask = np.asarray(image.getchannel("A")) > alpha_threshold
    normalized = _normalize_mask_to_canvas(raw_mask, image_size=image_size)
    return {
        "raw_mask": raw_mask,
        "normalized_mask": normalized,
        "quality": _mask_quality(raw_mask),
        "normalized_quality": _mask_quality(normalized),
    }


def _resolve_variant(model_path: str, subfolder: str, variant: Optional[str]) -> Optional[str]:
    if variant in (None, "", "none", "None", "null", "auto", "Auto"):
        if model_path == "tencent/Hunyuan3D-2.1" or subfolder == "hunyuan3d-dit-v2-1":
            return None
        return "fp16"
    return variant


def _detect_hunyuan_repo_flavor(hunyuan_root: str) -> str:
    if os.path.isdir(os.path.join(hunyuan_root, "hy3dshape")):
        return "hunyuan3d_2_1"
    if os.path.isdir(os.path.join(hunyuan_root, "hy3dgen")):
        return "hunyuan3d_2_0"
    raise RuntimeError(
        f"Cannot detect Hunyuan repo flavor under {hunyuan_root}. "
        "Expected either hy3dgen/ or hy3dshape/."
    )


def _run_shape_generation_once(
    *,
    image,
    torch,
    args,
    extra_vae_model_path: Optional[str],
    extra_vae_subfolder: Optional[str],
    extra_vae_variant: Optional[str],
):
    if args.repo_flavor == "hunyuan3d_2_1":
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(args.model_path)
        if hasattr(pipeline, "to"):
            pipeline.to(args.device)
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
        mesh = pipeline(
            image=image,
            num_inference_steps=args.num_inference_steps,
            octree_resolution=args.octree_resolution,
            num_chunks=args.num_chunks,
            generator=generator,
            output_type=args.output_type,
        )[0]
        return mesh, {
            "loaded": False,
            "reason": "extra_vae_not_applicable_for_hunyuan3d_2_1",
        }

    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.model_path,
        subfolder=args.subfolder,
        variant=args.variant,
        device=args.device,
    )
    extra_vae_info = _maybe_load_extra_vae(
        pipeline=pipeline,
        model_path=args.model_path,
        subfolder=args.subfolder,
        variant=args.variant,
        extra_vae_model_path=extra_vae_model_path,
        extra_vae_subfolder=extra_vae_subfolder,
        extra_vae_variant=extra_vae_variant,
    )
    if hasattr(pipeline, "to"):
        pipeline.to(args.device)

    generator = torch.manual_seed(args.seed)
    mesh = pipeline(
        image=image,
        num_inference_steps=args.num_inference_steps,
        octree_resolution=args.octree_resolution,
        num_chunks=args.num_chunks,
        generator=generator,
        output_type=args.output_type,
    )[0]
    return mesh, extra_vae_info


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a mesh from an input image with Hunyuan3D-2."
    )
    parser.add_argument(
        "--hunyuan3d_dir",
        required=True,
        help="Path to the local Hunyuan3D-2 repository.",
    )
    parser.add_argument(
        "--input_image",
        required=True,
        help="Input image used for shape generation.",
    )
    parser.add_argument(
        "--mask_image",
        default=None,
        help="Optional alpha mask aligned with --input_image.",
    )
    parser.add_argument(
        "--input_mesh",
        default=None,
        help="Optional existing mesh path. When provided, skip shape generation and only run texture generation.",
    )
    parser.add_argument(
        "--run_rembg",
        action="store_true",
        help="Run Hunyuan3D-2 official background removal before shape generation.",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Directory where the exported mesh will be written.",
    )
    parser.add_argument(
        "--model_path",
        default="tencent/Hunyuan3D-2",
        help="Hugging Face model id or local pretrained model directory.",
    )
    parser.add_argument(
        "--extra_vae_model_path",
        default=None,
        help="Optional Hugging Face model id or local path for an extra VAE checkpoint.",
    )
    parser.add_argument(
        "--extra_vae_subfolder",
        default=None,
        help="Optional VAE subfolder. Only used when you explicitly want to override the pipeline VAE.",
    )
    parser.add_argument(
        "--extra_vae_variant",
        default=None,
        help="Optional VAE checkpoint variant. Defaults to --variant.",
    )
    parser.add_argument(
        "--subfolder",
        default="hunyuan3d-dit-v2-0",
        help="Model subfolder inside the Hugging Face repo or local model cache.",
    )
    parser.add_argument(
        "--variant",
        default="auto",
        help="Checkpoint variant forwarded to from_pretrained. Use 'auto' to pick fp16 for 2.0/mini and None for 2.1.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Target device for the pipeline, e.g. cuda, cuda:0, cpu.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=12345,
        help="Random seed used for mesh generation.",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--octree_resolution",
        type=int,
        default=380,
        help="Octree resolution used by Hunyuan3D shape generation.",
    )
    parser.add_argument(
        "--num_chunks",
        type=int,
        default=20000,
        help="Chunk count used during marching cubes / export.",
    )
    parser.add_argument(
        "--output_type",
        default="trimesh",
        help="Mesh output type requested from Hunyuan3D.",
    )
    parser.add_argument(
        "--run_texgen",
        action="store_true",
        help="Run Hunyuan3D Paint to texture the generated mesh.",
    )
    parser.add_argument(
        "--texgen_model_path",
        default=None,
        help="Hugging Face model id or local path for the Hunyuan3D Paint weights.",
    )
    parser.add_argument(
        "--texgen_subfolder",
        default="hunyuan3d-paint-v2-0",
        help="Texture generation subfolder inside the texgen model path.",
    )
    parser.add_argument(
        "--texgen_device",
        default=None,
        help="Optional device override for the Hunyuan3D Paint pipeline. Defaults to --device.",
    )
    parser.add_argument(
        "--mesh_filename",
        default="mesh.glb",
        help="Output mesh filename. Extension controls export format.",
    )
    parser.add_argument(
        "--preprocess_mode",
        default="square_foreground",
        choices=["none", "square_foreground"],
        help="Input preprocessing applied before generation. square_foreground keeps the masked object centered on a square canvas so the model's CenterCrop does not cut off the vehicle.",
    )
    parser.add_argument(
        "--foreground_scale",
        type=float,
        default=0.82,
        help="Target foreground occupancy ratio when preprocess_mode=square_foreground.",
    )
    parser.add_argument(
        "--alpha_threshold",
        type=int,
        default=8,
        help="Alpha threshold used for foreground bbox diagnostics/preprocessing.",
    )
    args = parser.parse_args()
    if args.extra_vae_model_path == "":
        args.extra_vae_model_path = None
    if args.extra_vae_subfolder == "":
        args.extra_vae_subfolder = None
    if args.extra_vae_variant == "":
        args.extra_vae_variant = None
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

    raw_image = _load_image_rgba(args.input_image, args.mask_image)
    raw_image.save(os.path.join(args.out_dir, "mesh_input_raw_rgba.png"))
    _simulate_encoder_center_crop(raw_image).save(
        os.path.join(args.out_dir, "encoder_view_raw.png")
    )
    image = _maybe_remove_background(raw_image, args.run_rembg)
    preprocessed_image, preprocess_info = _prepare_input_image(
        image,
        preprocess_mode=args.preprocess_mode,
        foreground_scale=args.foreground_scale,
        alpha_threshold=args.alpha_threshold,
    )
    preprocessed_image.save(os.path.join(args.out_dir, "mesh_input_rgba.png"))
    _simulate_encoder_center_crop(preprocessed_image).save(
        os.path.join(args.out_dir, "encoder_view_preprocessed.png")
    )
    image = preprocessed_image
    input_image_info = _input_image_info(
        preprocessed_image,
        args.run_rembg,
        alpha_threshold=args.alpha_threshold,
    )
    input_silhouette = _collect_input_silhouette(
        preprocessed_image,
        alpha_threshold=args.alpha_threshold,
    )
    _save_bool_mask(
        input_silhouette["normalized_mask"],
        os.path.join(args.out_dir, "input_silhouette.png"),
    )
    extra_vae_info = None
    shape_attempts = []
    with open(os.path.join(args.out_dir, "load_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "repo_flavor": args.repo_flavor,
                "input_image_path": os.path.abspath(args.input_image),
                "mask_image_path": os.path.abspath(args.mask_image) if args.mask_image else None,
                "model_path": args.model_path,
                "subfolder": args.subfolder,
                "variant": args.variant,
                "extra_vae": extra_vae_info,
                "shape_attempts": shape_attempts,
                "preprocess": preprocess_info,
                "input_image": input_image_info,
                "input_silhouette": {
                    "quality": input_silhouette["quality"],
                    "normalized_quality": input_silhouette["normalized_quality"],
                },
                "input_mesh": args.input_mesh,
            },
            f,
            indent=2,
        )
    if args.input_mesh:
        import trimesh

        mesh = trimesh.load(args.input_mesh, force="mesh")
        shape_only_path = os.path.abspath(args.input_mesh)
    else:
        mesh = None
        explicit_extra_vae = bool(
            args.extra_vae_model_path or args.extra_vae_subfolder or args.extra_vae_variant
        )
        attempt_configs = [
            {
                "label": "primary",
                "extra_vae_model_path": args.extra_vae_model_path,
                "extra_vae_subfolder": args.extra_vae_subfolder,
                "extra_vae_variant": args.extra_vae_variant,
            }
        ]
        fallback_extra_vae = None
        if not explicit_extra_vae:
            fallback_extra_vae = _default_extra_vae_for_model(
                args.model_path, args.subfolder
            )
            if fallback_extra_vae is not None:
                attempt_configs.append(
                    {
                        "label": "fallback_extra_vae",
                        "extra_vae_model_path": fallback_extra_vae["model_path"],
                        "extra_vae_subfolder": fallback_extra_vae["subfolder"],
                        "extra_vae_variant": fallback_extra_vae["variant"],
                    }
                )

        last_error = None
        for attempt in attempt_configs:
            try:
                mesh, extra_vae_info = _run_shape_generation_once(
                    image=image,
                    torch=torch,
                    args=args,
                    extra_vae_model_path=attempt["extra_vae_model_path"],
                    extra_vae_subfolder=attempt["extra_vae_subfolder"],
                    extra_vae_variant=attempt["extra_vae_variant"],
                )
                if mesh is None:
                    raise RuntimeError("pipeline returned None mesh")
                shape_attempts.append(
                    {
                        "label": attempt["label"],
                        "status": "ok",
                        "extra_vae": extra_vae_info,
                    }
                )
                break
            except Exception as exc:
                last_error = exc
                shape_attempts.append(
                    {
                        "label": attempt["label"],
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "extra_vae_request": {
                            "model_path": attempt["extra_vae_model_path"],
                            "subfolder": attempt["extra_vae_subfolder"],
                            "variant": attempt["extra_vae_variant"],
                        },
                    }
                )
                mesh = None

        if mesh is None:
            with open(
                os.path.join(args.out_dir, "load_info.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(
                    {
                        "repo_flavor": args.repo_flavor,
                        "input_image_path": os.path.abspath(args.input_image),
                        "mask_image_path": os.path.abspath(args.mask_image) if args.mask_image else None,
                        "model_path": args.model_path,
                        "subfolder": args.subfolder,
                        "variant": args.variant,
                        "extra_vae": extra_vae_info,
                        "shape_attempts": shape_attempts,
                        "preprocess": preprocess_info,
                        "input_image": input_image_info,
                        "input_silhouette": {
                            "quality": input_silhouette["quality"],
                            "normalized_quality": input_silhouette["normalized_quality"],
                        },
                        "input_mesh": args.input_mesh,
                        "error": {
                            "stage": "shape_generation",
                            "message": str(last_error),
                            "type": type(last_error).__name__ if last_error else None,
                        },
                    },
                    f,
                    indent=2,
                )
            raise RuntimeError(
                f"Hunyuan3D shape generation failed after {len(shape_attempts)} attempt(s). "
                f"Last error: {last_error}"
            )
        shape_only_path = os.path.join(args.out_dir, f"shape_only_{args.mesh_filename}")
        if hasattr(mesh, "export"):
            mesh.export(shape_only_path)

    shape_stats = _mesh_stats(mesh)
    if getattr(mesh, "vertices", None) is not None and len(mesh.vertices) > 0:
        vertices_np = np.asarray(mesh.vertices)
        shape_stats["input_silhouette_alignment"] = _mesh_input_silhouette_alignment(
            vertices_np,
            input_silhouette["normalized_mask"],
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
    }
    if args.run_texgen:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        texgen_model_path = _resolve_texgen_model_path(
            args.model_path, args.texgen_model_path
        )
        texgen_device = args.texgen_device or args.device
        pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(
            texgen_model_path,
            subfolder=args.texgen_subfolder,
        )
        if hasattr(pipeline_texgen, "to"):
            pipeline_texgen.to(texgen_device)
        mesh = pipeline_texgen(mesh, image=image)
        texgen_info = {
            "enabled": True,
            "model_path": texgen_model_path,
            "subfolder": args.texgen_subfolder,
            "device": texgen_device,
        }

    out_path = os.path.join(args.out_dir, args.mesh_filename)
    if not hasattr(mesh, "export"):
        raise TypeError(
            f"Hunyuan3D returned an unsupported mesh object of type {type(mesh)!r}"
        )
    mesh.export(out_path)
    final_stats = _mesh_stats(mesh)
    if getattr(mesh, "vertices", None) is not None and len(mesh.vertices) > 0:
        final_stats["input_silhouette_alignment"] = _mesh_input_silhouette_alignment(
            np.asarray(mesh.vertices),
            input_silhouette["normalized_mask"],
        )
    final_quality_flags = _mesh_quality_flags(final_stats)
    with open(os.path.join(args.out_dir, "load_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "repo_flavor": args.repo_flavor,
                "input_image_path": os.path.abspath(args.input_image),
                "mask_image_path": os.path.abspath(args.mask_image) if args.mask_image else None,
                "model_path": args.model_path,
                "subfolder": args.subfolder,
                "variant": args.variant,
                "extra_vae": extra_vae_info,
                "shape_attempts": shape_attempts,
                "preprocess": preprocess_info,
                "input_image": input_image_info,
                "input_silhouette": {
                    "quality": input_silhouette["quality"],
                    "normalized_quality": input_silhouette["normalized_quality"],
                },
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
    print(f"[ok] saved mesh: {out_path}")


if __name__ == "__main__":
    main()
