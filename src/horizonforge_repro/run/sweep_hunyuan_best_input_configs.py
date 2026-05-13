import argparse
import json
import os
import subprocess
import sys


def _default_configs() -> list[dict]:
    return [
        {
            "name": "mini_v2_s12345",
            "model_path": "tencent/Hunyuan3D-2mini",
            "subfolder": "hunyuan3d-dit-v2-mini",
            "variant": "fp16",
            "seed": 12345,
        },
        {
            "name": "mini_v2_s2026",
            "model_path": "tencent/Hunyuan3D-2mini",
            "subfolder": "hunyuan3d-dit-v2-mini",
            "variant": "fp16",
            "seed": 2026,
        },
        {
            "name": "mini_v2_s3407",
            "model_path": "tencent/Hunyuan3D-2mini",
            "subfolder": "hunyuan3d-dit-v2-mini",
            "variant": "fp16",
            "seed": 3407,
        },
        {
            "name": "full_v2_s12345",
            "model_path": "tencent/Hunyuan3D-2",
            "subfolder": "hunyuan3d-dit-v2-0",
            "variant": "fp16",
            "seed": 12345,
        },
        {
            "name": "full_v2_s2026",
            "model_path": "tencent/Hunyuan3D-2",
            "subfolder": "hunyuan3d-dit-v2-0",
            "variant": "fp16",
            "seed": 2026,
        },
        {
            "name": "v2_1_s12345",
            "model_path": "tencent/Hunyuan3D-2.1",
            "subfolder": "hunyuan3d-dit-v2-1",
            "variant": None,
            "seed": 12345,
        },
        {
            "name": "v2_1_s2026",
            "model_path": "tencent/Hunyuan3D-2.1",
            "subfolder": "hunyuan3d-dit-v2-1",
            "variant": None,
            "seed": 2026,
        },
    ]


def _run(cmd: list[str], env: dict) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def _score(load_info: dict) -> tuple:
    stats = load_info.get("shape_only_stats") or {}
    flags = load_info.get("shape_only_quality_flags") or {}
    pq = stats.get("projection_quality") or {}
    xy = pq.get("xy") or {}
    xz = pq.get("xz") or {}
    yz = pq.get("yz") or {}
    fragmented = 1 if flags.get("fragmented_projection") else 0
    near_isotropic = 1 if flags.get("near_isotropic_shape") else 0
    missing_uv = 1 if flags.get("missing_uv_texture") else 0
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
        missing_uv,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep Hunyuan shape generation configs for one fixed input image."
    )
    parser.add_argument("--hunyuan3d_dir", required=True)
    parser.add_argument("--input_image", required=True)
    parser.add_argument("--mask_image", default=None)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--octree_resolution", type=int, default=380)
    parser.add_argument("--num_chunks", type=int, default=20000)
    parser.add_argument("--run_rembg", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    src_root = os.path.join(root_dir, "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = src_root if not env.get("PYTHONPATH") else f"{src_root}:{env['PYTHONPATH']}"

    rows = []
    for cfg in _default_configs():
        cfg_out = os.path.join(out_dir, cfg["name"])
        os.makedirs(cfg_out, exist_ok=True)
        load_info_path = os.path.join(cfg_out, "load_info.json")
        if not (args.skip_existing and os.path.exists(load_info_path)):
            cmd = [
                args.python_bin,
                "-m",
                "horizonforge_repro.run.generate_mesh_with_hunyuan3d",
                "--hunyuan3d_dir",
                os.path.abspath(args.hunyuan3d_dir),
                "--input_image",
                os.path.abspath(args.input_image),
                "--out_dir",
                cfg_out,
                "--model_path",
                cfg["model_path"],
                "--subfolder",
                cfg["subfolder"],
                "--device",
                args.device,
                "--seed",
                str(cfg["seed"]),
                "--num_inference_steps",
                str(args.num_inference_steps),
                "--octree_resolution",
                str(args.octree_resolution),
                "--num_chunks",
                str(args.num_chunks),
                "--mesh_filename",
                f"{cfg['name']}.glb",
            ]
            if cfg["variant"]:
                cmd.extend(["--variant", cfg["variant"]])
            if args.mask_image:
                cmd.extend(["--mask_image", os.path.abspath(args.mask_image)])
            if args.run_rembg:
                cmd.append("--run_rembg")
            _run(cmd, env)

        if not os.path.exists(load_info_path):
            rows.append({"name": cfg["name"], "status": "missing_load_info"})
            continue

        with open(load_info_path, "r", encoding="utf-8") as f:
            load_info = json.load(f)

        shape_stats = load_info.get("shape_only_stats") or {}
        shape_flags = load_info.get("shape_only_quality_flags") or {}
        rows.append(
            {
                "name": cfg["name"],
                "model_path": cfg["model_path"],
                "subfolder": cfg["subfolder"],
                "variant": cfg["variant"],
                "seed": cfg["seed"],
                "input_image": os.path.abspath(args.input_image),
                "mask_image": os.path.abspath(args.mask_image) if args.mask_image else None,
                "run_rembg": bool(args.run_rembg),
                "load_info_path": load_info_path,
                "shape_only_path": load_info.get("shape_only_path"),
                "shape_only_stats": shape_stats,
                "shape_only_quality_flags": shape_flags,
                "score_key": list(_score(load_info)),
            }
        )

    ranked = sorted([row for row in rows if row.get("shape_only_stats")], key=lambda row: tuple(row["score_key"]))
    summary = {"ranked": ranked, "all": rows}
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[ok] wrote summary: {summary_path}")
    for idx, row in enumerate(ranked, start=1):
        pq = (row.get("shape_only_stats") or {}).get("projection_quality") or {}
        xy = pq.get("xy") or {}
        print(
            f"[rank {idx}] {row['name']} "
            f"fragmented={row['shape_only_quality_flags'].get('fragmented_projection', False)} "
            f"xy_comp={xy.get('component_count')} "
            f"xy_largest={xy.get('largest_component_ratio')}"
        )


if __name__ == "__main__":
    main()
