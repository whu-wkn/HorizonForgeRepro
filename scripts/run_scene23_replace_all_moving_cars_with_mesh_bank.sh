#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python}"
SRC_DIR="${SRC_DIR:-$ROOT_DIR/src}"

DRIVESTUDIO_DIR="${DRIVESTUDIO_DIR:-$ROOT_DIR/third_party/drivestudio}"
DATA_ROOT="${DATA_ROOT:-$ROOT_DIR/third_party/drivestudio/data/waymo/processed/training}"
CKPT="${CKPT:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth}"
ASSET_BANK_JSON="${ASSET_BANK_JSON:-$ROOT_DIR/work_dirs/scene23_vehicle_asset_bank_loose_v1/vehicle_mesh_manifest.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/work_dirs/official_omnire/scene23_full_30k_v2/replace_all_moving_cars_mesh_bank_v1}"
MAPPING_JSON="${MAPPING_JSON:-$OUT_DIR/scene23_dynamic_mesh_mapping.json}"

TRAJ_TYPE="${TRAJ_TYPE:-front_center_interp}"
TARGET_FRAMES="${TARGET_FRAMES:-60}"
NOVEL_TARGET_FRAMES="${NOVEL_TARGET_FRAMES:-$TARGET_FRAMES}"
TRAJ_SLICE_START="${TRAJ_SLICE_START:-0}"
TRAJ_SLICE_END="${TRAJ_SLICE_END:--1}"
FPS="${FPS:-24}"
TARGET_TRIANGLES="${TARGET_TRIANGLES:-25000}"
TRAJECTORY_EDIT_JSON="${TRAJECTORY_EDIT_JSON:-}"
EXTRA_OPTS_STR="${EXTRA_OPTS_STR:-}"

EXTRA_OPTS_ARR=()
if [[ -n "$EXTRA_OPTS_STR" ]]; then
  # shellcheck disable=SC2206
  EXTRA_OPTS_ARR=($EXTRA_OPTS_STR)
fi
TRAJECTORY_EDIT_ARGS=()
if [[ -n "$TRAJECTORY_EDIT_JSON" ]]; then
  TRAJECTORY_EDIT_ARGS=(--trajectory_edit_json "$TRAJECTORY_EDIT_JSON")
fi

mkdir -p "$OUT_DIR"

python - <<'PY' "$ASSET_BANK_JSON" "$MAPPING_JSON"
import json, sys, pathlib
asset_bank_json = pathlib.Path(sys.argv[1])
mapping_json = pathlib.Path(sys.argv[2])
bank = json.loads(asset_bank_json.read_text())
items = bank["items"]
by_scene_id = {int(row["instance_id"]): row for row in items}
model_to_scene = {
    0: 4,
    1: 28,
    2: 42,
    3: 51,
    4: 49,
    5: 67,
    6: 77,
    7: 101,
    8: 110,
    9: 129,
    10: 144,
}
special_overrides = {
    51: {
        "mesh_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_rigid025_redcar_waymo051_single_texgen_v1/rigid025_redcar_waymo051_single_texgen.glb",
        "texture_image_path": None,
        "mesh_pre_rotate_xyz_deg": [90.0, 0.0, 0.0],
        "mesh_yaw_offset_deg": 0.0,
        "mesh_scale_mult": 1.0,
        "mesh_scale_mode": "per_axis",
        "material_shader": "defaultUnlit",
        "target_triangles": 60000,
    },
    67: {
        "mesh_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance067_single_texgen_v1/instance067_single_texgen.glb",
        "texture_image_path": None,
        "mesh_pre_rotate_xyz_deg": [90.0, 0.0, 0.0],
        "mesh_yaw_offset_deg": 180.0,
        "mesh_scale_mult": 1.0,
        "mesh_scale_mode": "per_axis",
        "material_shader": "defaultUnlit",
        "target_triangles": 60000,
        "fallback_mesh_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance067_single_texgen_v1/shape_only_instance067_single_texgen.glb",
        "fallback_texture_image_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/scene23_vehicle_asset_bank_loose_v1/instance_067/crop/crop_rgb.png",
    },
    129: {
        "mesh_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance129_single_texgen_v1/instance129_single_texgen.glb",
        "texture_image_path": None,
        "mesh_pre_rotate_xyz_deg": [90.0, 0.0, 0.0],
        "mesh_yaw_offset_deg": 180.0,
        "mesh_scale_mult": 1.0,
        "mesh_scale_mode": "per_axis",
        "material_shader": "defaultUnlit",
        "target_triangles": 60000,
        "fallback_mesh_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance129_single_texgen_v1/shape_only_instance129_single_texgen.glb",
        "fallback_texture_image_path": "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/scene23_vehicle_asset_bank_loose_v1/instance_129/crop/crop_rgb.png",
    },
}
payload = {"items": []}
for model_id, scene_id in model_to_scene.items():
    row = by_scene_id.get(scene_id)
    if row is None:
        continue
    item = {
        "replace_instance_id": int(model_id),
        "scene_instance_id": int(scene_id),
        "mesh_path": row["mesh_path"],
        "texture_image_path": row.get("crop_path"),
        "mesh_pre_rotate_xyz_deg": [90.0, 0.0, 0.0],
        "mesh_yaw_offset_deg": 0.0,
        "mesh_scale_mult": 1.0,
        "mesh_scale_mode": "per_axis",
        "material_shader": "defaultUnlit",
    }
    override = special_overrides.get(scene_id)
    if override:
        mesh_path = pathlib.Path(override["mesh_path"])
        if mesh_path.exists():
            applied = {k: v for k, v in override.items() if not k.startswith("fallback_")}
        else:
            applied = {k: v for k, v in override.items() if not k.startswith("fallback_")}
            fallback_mesh_path = override.get("fallback_mesh_path")
            if fallback_mesh_path:
                applied["mesh_path"] = fallback_mesh_path
            if "fallback_texture_image_path" in override:
                applied["texture_image_path"] = override["fallback_texture_image_path"]
        item.update(applied)
    payload["items"].append(item)
mapping_json.parent.mkdir(parents=True, exist_ok=True)
mapping_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"[ok] wrote {mapping_json}")
PY

PYTHONPATH="$SRC_DIR" "$PYTHON_BIN" -m horizonforge_repro.run.render_omnire_multi_mesh_replacement \
  --drivestudio_dir "$DRIVESTUDIO_DIR" \
  --ckpt "$CKPT" \
  --multi_replace_json "$MAPPING_JSON" \
  "${TRAJECTORY_EDIT_ARGS[@]}" \
  --out_dir "$OUT_DIR" \
  --traj_type "$TRAJ_TYPE" \
  --target_frames "$TARGET_FRAMES" \
  --novel_target_frames "$NOVEL_TARGET_FRAMES" \
  --traj_slice_start "$TRAJ_SLICE_START" \
  --traj_slice_end "$TRAJ_SLICE_END" \
  --fps "$FPS" \
  --target_triangles "$TARGET_TRIANGLES" \
  --opts "data.data_root=$DATA_ROOT" "${EXTRA_OPTS_ARR[@]}"
