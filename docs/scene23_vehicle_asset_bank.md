# Scene23 Vehicle Mesh Asset Bank

这份资产库的目标是把 `scene23` 里可见的车辆实例转成可复用 mesh，后续做车辆移动、替换、删除或交互编辑时，可以直接按 `instance_id` 找到对应资产。

## 位置

- 资产库目录：`work_dirs/scene23_vehicle_asset_bank_loose_v1`
- 索引 JSON：`work_dirs/scene23_vehicle_asset_bank_loose_v1/vehicle_mesh_manifest.json`
- 索引 TSV：`work_dirs/scene23_vehicle_asset_bank_loose_v1/vehicle_mesh_manifest.tsv`
- 全量预览图：`work_dirs/scene23_vehicle_asset_bank_loose_v1/mesh_asset_all_preview.jpg`
- crop 预览：`work_dirs/scene23_vehicle_asset_bank_loose_v1/contact_sheet_crops.jpg`
- SAM 预览：`work_dirs/scene23_vehicle_asset_bank_loose_v1/contact_sheet_sam_overlays.jpg`

每个车辆目录结构如下：

```text
instance_144/
  crop/
    crop_rgb.png
    crop_box_mask.png
    frame_with_box.jpg
    manifest.json
  sam/
    sam_mask.png
    sam_overlay.png
    manifest.json
  mesh/
    instance_144.glb
    shape_only_instance_144.glb
    load_info.json
    shape_proj_xy.png
    shape_proj_xz.png
    shape_proj_yz.png
    mesh_generation.log
  asset_record.json
```

## 当前结果

- Waymo `scene23` 里共有 `69` 个 Vehicle instance。
- 严格筛选得到 `24` 个高质量 crop/SAM 候选。
- 宽松筛选得到 `51` 个可用 crop/SAM 候选。
- 当前已为这 `51` 个候选全部生成 shape-only mesh。
- 另外 `18` 个车辆没有合格观测，通常是太远、严重截断、投影面积太小或不在当前相机视野里。

当前 mesh 是 shape-only：

- 有 `.glb` 几何。
- 没有 UV / PBR texture。
- `load_info.json` 中通常会标记 `missing_uv_texture=True` 和 `constant_vertex_color=True`。

这个选择是刻意的：全场景批量生成时，Hunyuan texgen 对单车耗时很长，不适合一次性给所有候选跑。后续应只对需要编辑或展示的关键车辆补 texgen。

## 复跑命令

生成 crop + SAM 资产库：

```bash
OUT_DIR=/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/scene23_vehicle_asset_bank_loose_v1 \
MIN_CLIP_RATIO=0.2 \
MAX_DISTANCE=120.0 \
MIN_AREA_RATIO=0.0001 \
CROP_PADDING=0.18 \
/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_scene23_vehicle_asset_bank.sh
```

为全部可用候选生成 shape-only mesh：

```bash
OUT_DIR=/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/scene23_vehicle_asset_bank_loose_v1 \
GENERATE_MESH=1 \
MESH_LIMIT=0 \
SKIP_EXISTING=1 \
RUN_TEXGEN=0 \
HUNYUAN_DEVICE=cuda:0 \
/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_scene23_vehicle_asset_bank.sh
```

只给 top-N 候选补纹理：

```bash
OUT_DIR=/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/scene23_vehicle_asset_bank_loose_v1 \
GENERATE_MESH=1 \
MESH_LIMIT=5 \
SKIP_EXISTING=1 \
RUN_TEXGEN=1 \
HUNYUAN_DEVICE=cuda:0 \
TEXGEN_DEVICE=cuda:0 \
/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_scene23_vehicle_asset_bank.sh
```

注意：texgen 很慢。建议只对当前要操作或展示的车辆单独补纹理。

## 后续接入建议

后续渲染或交互编辑时，不需要重新做 crop/SAM/Hunyuan。直接从 `vehicle_mesh_manifest.json` 读取：

- `instance_id`
- `mesh_path`
- `crop_path`
- `sam_mask_path`
- `frame_id`
- `camera_id`
- `extents`

对于视觉展示，优先从面积大、SAM 分数高、`weak_input_silhouette_alignment` 未触发的车辆里选资产。对于远处小车，可用 shape-only mesh 做碰撞/占位，但不建议直接作为最终视觉资产。
