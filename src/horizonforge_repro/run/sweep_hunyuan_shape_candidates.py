import argparse
import json
import os
import subprocess
import sys
from typing import Optional


def _candidate(name: str, input_image: str, *, mask_image: Optional[str] = None, run_rembg: bool = False) -> dict:
    return {
        "name": name,
        "input_image": os.path.abspath(input_image),
        "mask_image": os.path.abspath(mask_image) if mask_image else None,
        "run_rembg": bool(run_rembg),
    }


def _default_candidates(root_dir: str) -> list[dict]:
    w = os.path.join(root_dir, "work_dirs")
    return [
        _candidate(
            "grabcut_rgba",
            os.path.join(w, "instance144_best_crop", "crop_grabcut_rgba.png"),
        ),
        _candidate(
            "grabcut_masked_rgb",
            os.path.join(w, "instance144_best_crop", "crop_rgb.png"),
            mask_image=os.path.join(w, "instance144_best_crop", "crop_grabcut_mask.png"),
        ),
        _candidate(
            "sam_masked_rgb",
            os.path.join(w, "instance144_best_crop", "crop_rgb.png"),
            mask_image=os.path.join(w, "instance144_sam_mask", "sam_mask.png"),
        ),
        _candidate(
            "pix2gestalt_recon",
            os.path.join(
                w,
                "mesh_harvest_instance144_pix2gestalt_sam_autovae",
                "pix2gestalt",
                "recon_00.png",
            ),
        ),
        _candidate(
            "pix2gestalt_recon_rembg",
            os.path.join(
                w,
                "mesh_harvest_instance144_pix2gestalt_sam_autovae",
                "pix2gestalt",
                "recon_00.png",
            ),
            run_rembg=True,
        ),
    ]


def _run(cmd: list[str], env: dict) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _score_candidate(load_info: dict) -> tuple:
    stats = load_info.get("shape_only_stats") or {}
    flags = load_info.get("shape_only_quality_flags") or {}
    pq = stats.get("projection_quality") or {}
    xy = pq.get("xy") or {}
    xz = pq.get("xz") or {}
    yz = pq.get("yz") or {}
    fragmented = 1 if flags.get("fragmented_projection") else 0
    missing_uv = 1 if flags.get("missing_uv_texture") else 0
    near_isotropic = 1 if flags.get("near_isotropic_shape") else 0
    return (
        fragmented,
        near_isotropic,
        xy.get("component_count", 10**9),
        -xy.get("largest_component_ratio", 0.0),
        xz.get("component_count", 10**9),
        -xz.get("largest_component_ratio", 0.0),
        yz.get("component_count", 10**9),
        -yz.get("largest_component_ratio", 0.0),
        -stats.get("extent_minmax_ratio", 0.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple Hunyuan3D shape-only candidates and summarize quality.")
    parser.add_argument("--root_dir", default=None, help="Project root. Defaults to HorizonForgeRepro repo root.")
    parser.add_argument("--hunyuan3d_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model_path", default="tencent/Hunyuan3D-2mini")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-mini")
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--octree_resolution", type=int, default=380)
    parser.add_argument("--num_chunks", type=int, default=20000)
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    root_dir = os.path.abspath(args.root_dir or os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    env = os.environ.copy()
    src_root = os.path.abspath(os.path.join(root_dir, "src"))
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_root if not existing_pythonpath else f"{src_root}:{existing_pythonpath}"

    summary = []
    for cand in _default_candidates(root_dir):
        cand_out = os.path.join(out_dir, cand["name"])
        os.makedirs(cand_out, exist_ok=True)
        load_info_path = os.path.join(cand_out, "load_info.json")
        if not (args.skip_existing and os.path.exists(load_info_path)):
            cmd = [
                args.python_bin,
                "-m",
                "horizonforge_repro.run.generate_mesh_with_hunyuan3d",
                "--hunyuan3d_dir",
                os.path.abspath(args.hunyuan3d_dir),
                "--input_image",
                cand["input_image"],
                "--out_dir",
                cand_out,
                "--model_path",
                args.model_path,
                "--subfolder",
                args.subfolder,
                "--variant",
                args.variant,
                "--device",
                args.device,
                "--seed",
                str(args.seed),
                "--num_inference_steps",
                str(args.num_inference_steps),
                "--octree_resolution",
                str(args.octree_resolution),
                "--num_chunks",
                str(args.num_chunks),
                "--mesh_filename",
                f"{cand['name']}.glb",
            ]
            if cand["mask_image"]:
                cmd.extend(["--mask_image", cand["mask_image"]])
            if cand["run_rembg"]:
                cmd.append("--run_rembg")
            _run(cmd, env)

        if not os.path.exists(load_info_path):
            summary.append({"name": cand["name"], "status": "missing_load_info"})
            continue

        with open(load_info_path, "r", encoding="utf-8") as f:
            load_info = json.load(f)
        stats = load_info.get("shape_only_stats") or {}
        flags = load_info.get("shape_only_quality_flags") or {}
        pq = stats.get("projection_quality") or {}
        summary.append(
            {
                "name": cand["name"],
                "input_image": cand["input_image"],
                "mask_image": cand["mask_image"],
                "run_rembg": cand["run_rembg"],
                "load_info_path": load_info_path,
                "shape_only_path": load_info.get("shape_only_path"),
                "shape_only_stats": stats,
                "shape_only_quality_flags": flags,
                "score_key": list(_score_candidate(load_info)),
                "projection_quality": pq,
            }
        )

    ranked = sorted(
        [row for row in summary if row.get("shape_only_stats")],
        key=lambda row: tuple(row["score_key"]),
    )
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked, "all": summary}, f, indent=2)
    print(f"[ok] wrote summary: {summary_path}")
    for idx, row in enumerate(ranked, start=1):
        pq = row.get("projection_quality", {})
        xy = pq.get("xy", {})
        print(
            f"[rank {idx}] {row['name']} "
            f"fragmented={row['shape_only_quality_flags'].get('fragmented_projection', False)} "
            f"xy_comp={xy.get('component_count')} "
            f"xy_largest={xy.get('largest_component_ratio')}"
        )


if __name__ == "__main__":
    main()
