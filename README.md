# HorizonForge Repro (Paper-Faithful Reimplementation)

这是一个围绕论文组件搭建的 HorizonForge 复现工程。由于 HorizonForge 官方仓库和 checkpoint 截至 `2026-03-29` 仍未公开，本工程当前采用论文里明确提到、且已经公开的官方子组件做 **paper-faithful reimplementation**，主线优先级如下：

1. `DriveStudio / OmniRe` 官方实现：负责 3D Gaussian scene harvesting
2. `pix2gestalt` + `Hunyuan3D` 风格组件：负责 mesh harvesting / insertion
3. `TrajectoryCrafter` / `CogVideoX` 方向：负责视频扩散渲染与细化

当前已经跑通的，是第 1 步的官方 `DriveStudio / OmniRe` 路径。

## 当前已验证的官方路径

### 1. Waymo scene-flow 原始数据

`DriveStudio` 的 Waymo 预处理要求使用 **scene-flow 版本** 的 `.tfrecord`。普通 Waymo camera-label 版本会在官方 `save_lidar()` 流程里报错。

本地已验证可用的原始文件：

- `third_party/drivestudio/data/waymo/raw/segment-10455472356147194054_1560_000_1580_000_with_camera_labels.tfrecord`

对应 `DriveStudio` 文档中的 `scene_idx=23`。

### 2. 官方预处理

可直接复跑：

```bash
bash scripts/run_drivestudio_waymo_preprocess.sh
```

默认参数会处理：

- `scene_idx=23`
- `split=training`
- `process_keys=images lidar calib pose dynamic_masks objects`

处理结果目录：

- `third_party/drivestudio/data/waymo/processed/training/023`

### 3. 官方 OmniRe 训练

可直接复跑一个轻量的官方训练：

```bash
bash scripts/run_drivestudio_omnire_scene23.sh
```

默认参数：

- `scene_idx=23`
- `start_timestep=0`
- `end_timestep=4`
- `trainer.optim.num_iters=50`
- `data.pixel_source.load_sky_mask=False`
- `data.pixel_source.load_smpl=False`

这是一条为了先打通官方训练链路而保守裁剪过的配置，不是 HorizonForge 论文最终训练设置。

已验证输出形态：

- checkpoint: `work_dirs/official_omnire/<run_name>/checkpoint_final.pth`
- novel-view 视频: `work_dirs/official_omnire/<run_name>/videos/novel_*/front_center_interp.mp4`

### 4. 基于官方 OmniRe checkpoint 的最小轨迹编辑渲染

在 `scene23_t0_4_cpu_repro` 这个最小 checkpoint 上，已经验证了 wrapper 可以直接做 `RigidNodes` 编辑并重新渲染：

```bash
bash scripts/run_drivestudio_omnire_scene23_edit_render.sh
```

默认会读取：

- `examples/scene23_instance0_lateral_shift.json`

默认编辑内容：

- `instance_id=0`
- `offset_xyz=[0.0, 1.5, 0.0]`
- `frame_start=0`
- `frame_end=-1`

默认输出：

- `work_dirs/official_omnire/scene23_t0_4_cpu_repro/custom_render_edit_i0_shift/custom_novel_edit_i0_shift.mp4`

### 5. 本地对官方 DriveStudio 的最小补丁

为了让 `DriveStudio` 在“没有 sky mask / 没有人体 SMPL”的最小环境下稳定启动，我保留了 3 个本地补丁：

1. `datasets/base/pixel_source.py`
   - 为可选 mask 字段提供 `None` 初始化，避免 `load_sky_mask=False` 时访问未定义属性
2. `datasets/waymo/waymo_sourceloader.py`
   - 为 `self.smpl_human_all` 提供默认空字典，避免 `load_smpl=False` 时访问未定义属性
3. `models/trainers/base.py`
   - 在 loss 里兼容 `sky_masks is None` 的情况，允许无 sky supervision 的 smoke run

### 6. 最小 mesh harvesting pipeline

我已经把 `pix2gestalt -> Hunyuan3D-2` 的最小 harvesting orchestration 接上了：

- pix2gestalt 包装器：[complete_with_pix2gestalt.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/complete_with_pix2gestalt.py)
- Hunyuan3D shape 包装器：[generate_mesh_with_hunyuan3d.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/generate_mesh_with_hunyuan3d.py)
- harvesting orchestrator：[harvest_vehicle_mesh.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/harvest_vehicle_mesh.py)
- SAM box-prompt helper：[segment_with_sam_box.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/segment_with_sam_box.py)
- shell 入口：[run_vehicle_mesh_harvest.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_vehicle_mesh_harvest.sh)

它支持这条最小链路：

- `full image + visible mask`
- 可选 `auto_crop`
- 可选 `pix2gestalt` amodal completion
- `Hunyuan3D-2` shape generation
- 输出 `manifest.json`

调用方式：

```bash
INPUT_IMAGE=/path/to/frame.png \
VISIBLE_MASK=/path/to/mask.png \
bash scripts/run_vehicle_mesh_harvest.sh
```

如果暂时没有 pix2gestalt 权重，可以先跳过：

```bash
INPUT_IMAGE=/path/to/frame.png \
VISIBLE_MASK=/path/to/mask.png \
SKIP_PIX2GESTALT=1 \
bash scripts/run_vehicle_mesh_harvest.sh
```

当前已经验证成功、而且质量明显更稳的 shape 路线是：

- 输入：`crop_rgb.png + crop_grabcut_mask.png`
- shape：`Hunyuan3D-2`
- subfolder：`hunyuan3d-dit-v2-0`
- 不开 `rembg`
- 先只做 shape QA，再决定是否 texgen

`generate_mesh_with_hunyuan3d.py` 仍然保留了 `mini -> extra VAE fallback` 的兜底逻辑，因为 `mini` 经常在 marching cubes 阶段出现 `No surface found`。但从当前这辆 sedan 的 sweep 结果看，`full v2-0` 比 `mini` 稳得多，而且不会像 `mini + fallback` 那样频繁出现碎裂投影。

当前更可靠的经验是：

- 最佳输入不是 `pix2gestalt recon`，而是原始车辆 crop 加 grabcut mask
- 最佳 shape 不是 `mini`，而是 `Hunyuan3D-2 full v2-0`
- `texgen` 应该建立在通过 shape QA 的 mesh 上，而不是一开始就默认开启
- `rembg` 对这辆 sedan 没有表现出稳定收益，默认应关闭

本地已验证的真实 Waymo 车辆 mesh 输出：

- 车辆 crop：`work_dirs/instance144_best_crop/crop_rgb.png`
- 可见掩码：`work_dirs/instance144_best_crop/crop_grabcut_mask.png`
- mesh 输出：`work_dirs/mesh_harvest_instance144_autovae/mesh/instance144.glb`
- manifest：`work_dirs/mesh_harvest_instance144_autovae/manifest.json`

对应命令：

```bash
INPUT_IMAGE=work_dirs/instance144_best_crop/crop_rgb.png \
VISIBLE_MASK=work_dirs/instance144_best_crop/crop_grabcut_mask.png \
SKIP_PIX2GESTALT=1 \
HUNYUAN_MODEL_PATH=tencent/Hunyuan3D-2 \
HUNYUAN_SUBFOLDER=hunyuan3d-dit-v2-0 \
bash scripts/run_vehicle_mesh_harvest.sh
```

如果你希望先让 Hunyuan 自己做背景去除，可以再加：

```bash
HUNYUAN_RUN_REMBG=1
```

`pix2gestalt` 这一支现在已经打通，当前本地已验证成功的完整链路是：

- `SAM box prompt -> sam_mask.png`
- `pix2gestalt -> recon_00.png`
- `Hunyuan3D-2mini -> instance144_pix2gestalt_sam.glb`

对应输出：

- SAM 掩码：`work_dirs/instance144_sam_mask/sam_mask.png`
- amodal completion：`work_dirs/mesh_harvest_instance144_pix2gestalt_sam_autovae/pix2gestalt/recon_00.png`
- 最终 mesh：`work_dirs/mesh_harvest_instance144_pix2gestalt_sam_autovae/mesh/instance144_pix2gestalt_sam.glb`

在此基础上，当前本地已验证出的“更优 shape 候选”是：

- shape 输出：`work_dirs/hunyuan_instance144_best_input_config_sweep_v1/full_v2_s12345/shape_only_full_v2_s12345.glb`
- 运行记录：`work_dirs/hunyuan_instance144_best_input_config_sweep_v1/full_v2_s12345/load_info.json`
- 质量特征：三个投影面都是单连通块，`xy` 投影已出现完整车身轮廓

这条路线说明当前最主要的问题不是 Waymo crop 本身，而是我们之前默认押在 `mini / pix2gestalt / 过早 texgen` 上。对这类真实街景车辆，先用 `full v2-0` 生成 shape，再决定是否加 `Paint`，更合理。

为了复用这套参数，我另外加了一个现成入口：

```bash
bash scripts/run_hunyuan_best_mesh.sh
```

它现在默认走新的基线：`crop_rgb + grabcut mask + Hunyuan3D-2 full v2-0`，不开 `rembg`，不开 `texgen`。这版更适合先检查 mesh 本体是否成车形。

如果几何本体通过检查，再手动开启：

```bash
RUN_TEXGEN=1 bash scripts/run_hunyuan_best_mesh.sh
```

如果你明确要测试前景抠图对几何的影响，再手动开启：

```bash
RUN_REMBG=1 bash scripts/run_hunyuan_best_mesh.sh
```

一个容易被忽略的运行期依赖是 `CLIP ViT-L-14`。如果不预下载，`pix2gestalt` 会在运行时隐式下载它，而且速度可能非常慢。为了把这一步变成显式准备项，我补了一个脚本：

```bash
bash scripts/download_clip_vitl14.sh
```

当前本地缓存好的文件是：

- `~/.cache/clip/ViT-L-14.pt`（已验证可用）

为了避免手动重试下载，我补了一个可断点续传的脚本：

```bash
bash scripts/download_pix2gestalt_ckpt.sh
```

它会优先使用 `aria2c` 多连接下载；如果系统里没有 `aria2c`，再回退到 `wget -c`。

如果要用更接近论文前处理的 `SAM` box-prompt 掩码，也可以先下载一个 SAM checkpoint：

```bash
bash scripts/download_sam_ckpt.sh
```

然后在已有的 crop 上跑：

```bash
PYTHONPATH=src /home/lizhicheng/miniconda3/envs/uniscene_118/bin/python \
  -m horizonforge_repro.run.segment_with_sam_box \
  --input_image work_dirs/instance144_best_crop/crop_rgb.png \
  --manifest_json work_dirs/instance144_best_crop/manifest.json \
  --box_key inner_box_xyxy \
  --sam_ckpt third_party/pix2gestalt/ckpt/sam_vit_b.pth \
  --model_type vit_b \
  --out_dir work_dirs/instance144_sam_mask
```

## 已集成的开源组件

1. `OmniRe` / `DriveStudio`：3D Gaussian Splatting 的重建与渲染（高斯那一块）
   - 仓库：`third_party/drivestudio`
2. `pix2gestalt`：遮挡补全（用于 mesh harvesting 的 amodal inpainting）
   - 仓库：`third_party/pix2gestalt`
3. `TrajectoryCrafter`：视频扩散的替代/后处理（用于轨迹控制的视频生成/修复）
   - 仓库：`third_party/trajectorycrafter`（子模块中 `DepthCrafter` 已单独克隆）
4. `Difix3D+`：3D 重建伪影的单步扩散后处理（可选）
   - 仓库：`third_party/difix3d`
5. `StreetCrafter`：视频扩散修复（但本次 `simple-knn` 子模块拉取在当前网络环境下受限）
   - 如你需要它，请在可联网环境下补齐 `third_party/street_crafter/submodules`

## 当前最小可用目标

- 用 `DriveStudio / OmniRe` 官方路径重建并渲染 Waymo 场景
- 在此基础上继续补 mesh harvesting / insertion
- 最后再接入视频扩散渲染与细化

## 你需要准备的数据

- `Waymo` 或其它 DriveStudio 支持的数据（用于加载/构建 OmniRe 场景表示）
- 一个相机位姿序列（`poses.npy`，每帧 4x4 的 `cam_to_world` 矩阵）

> 论文中的 HorizonForge 还需要 multi-agent 轨迹编辑与 mesh 插入；这些部分在开源程度/训练成本上差异较大。本工程优先把“高斯渲染可控输入”的接口做实，便于你后续把“多车 3D 资产重新定位”接进去。

## 快速开始（接口层）

1. 确保已安装：本工程的 Python 依赖
   ```bash
   pip install -r requirements.txt
   ```
2. 各第三方模块的环境搭建参考 `scripts/INSTALL.md`
3. 渲染 Gaussian（自定义相机位姿）
   ```bash
   PYTHONPATH=src python -m horizonforge_repro.run.render_omnire_custom_traj \
     --drivestudio_dir third_party/drivestudio \
     --ckpt /path/to/omnire_ckpt.pt \
     --cfg /path/to/omnire.yaml \
     --poses_np /path/to/poses.npy \
     --out_dir outputs/omnire_render_custom_traj
   ```

4. （可选）按时间编辑某辆车的刚体轨迹（对 OmniRe 的 `RigidNodes`）

提供一个 JSON 文件，格式类似：
```json
[
  {
    "instance_id": 3,
    "frame_start": 0,
    "frame_end": 60,
    "offset_xyz": [0.0, 0.0, 2.0],
    "offset_heading_deg": 10.0,
    "set_visible": true
  }
]
```

然后运行：
```bash
PYTHONPATH=src python -m horizonforge_repro.run.render_omnire_custom_traj \
  --drivestudio_dir third_party/drivestudio \
  --ckpt /path/to/omnire_ckpt.pt \
  --cfg /path/to/omnire.yaml \
  --poses_np /path/to/poses.npy \
  --out_dir outputs/edit_instances \
  --edit_instances_json /path/to/edits.json
```

5. mesh replacement / reinsertion（已实跑通过）

入口脚本：

- [render_omnire_mesh_replacement.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/render_omnire_mesh_replacement.py)
- [run_omnire_mesh_replacement_scene23_i1.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_omnire_mesh_replacement_scene23_i1.sh)
- [run_omnire_mesh_replacement_scene23_i0.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_omnire_mesh_replacement_scene23_i0.sh)

这条链做的是：

- 用当前 OmniRe checkpoint 渲染原视频
- 临时隐藏目标 `RigidNodes` 实例
- 用 `Open3D` 按实例 `obj_to_world + box_size` 把 harvested mesh 渲染回相同相机轨迹
- 先用场景深度做遮挡，再用 `original - background` 的差分区域给 replacement 提供 fallback，输出 `original / replaced / compare / mesh_only`

直接复跑：

```bash
bash scripts/run_omnire_mesh_replacement_scene23_i1.sh
```

当前默认使用的 OmniRe checkpoint 是：

- `work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth`

默认目标实例是 `scene23_full_30k_v2` 里的左侧白车，也就是 `RigidNodes instance 1`。

本地已验证的输出：

- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/original.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/replaced.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/compare.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/debug_frames/composite_000.png`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/debug_frames/replacement_mask_000.png`

如果你想微调方向或大小，可以覆盖：

```bash
MESH_YAW_OFFSET_DEG=180 \
MESH_SCALE_MULT=1.05 \
REPLACEMENT_DIFF_THRESHOLD=10 \
bash scripts/run_omnire_mesh_replacement_scene23_i1.sh
```

6. mesh insertion（已实跑通过）

入口脚本：

- [run_omnire_mesh_insertion_scene23_anchor1.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_omnire_mesh_insertion_scene23_anchor1.sh)
- [run_omnire_mesh_insertion_scene23_anchor1_pix2gestalt_texgen.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_omnire_mesh_insertion_scene23_anchor1_pix2gestalt_texgen.sh)

这条链不会隐藏原车，而是沿用 `RigidNodes instance 1` 的位姿轨迹，在其局部坐标上施加 `(-8, 3, 0)` 的 offset，把 harvested mesh 当作新车插入场景。

推荐优先使用第二个入口。它固定到了目前验证过的可用组合：

- mesh: `pix2gestalt + Hunyuan3D-2 full_v2 + texgen`
- pre-rotate: `mesh_pre_rotate_xyz_deg=(90, 0, 0)`
- yaw: `180`
- scale_mode: `fit`

当前推荐结果目录：

- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1/original.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1/inserted.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1/compare.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1/debug_frames/composite_000.png`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_anchor1_pix2gestalt_texgen60f_rx90_y180_fit_v1/manifest.json`

直接复跑：

```bash
bash scripts/run_omnire_mesh_insertion_scene23_anchor1.sh
```

推荐配置直接复跑：

```bash
bash scripts/run_omnire_mesh_insertion_scene23_anchor1_pix2gestalt_texgen.sh
```

可覆盖的插入参数：

```bash
INSERT_LOCAL_OFFSET_X=-10 \
INSERT_LOCAL_OFFSET_Y=2 \
MESH_SCALE_MULT=1.05 \
bash scripts/run_omnire_mesh_insertion_scene23_anchor1.sh
```

推荐配置下，如果只想微调位置，可覆盖：

```bash
INSERT_LOCAL_OFFSET_X=-7 \
INSERT_LOCAL_OFFSET_Y=2.5 \
bash scripts/run_omnire_mesh_insertion_scene23_anchor1_pix2gestalt_texgen.sh
```

7. Hunyuan3D-2 full + Paint（进行中）

8. TrajectoryCrafter 视频 refine（已离线跑通）

入口脚本：

- [run_trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen.sh)
- [run_trajectorycrafter_smoke_mesh_replace_i0_v5.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_trajectorycrafter_smoke_mesh_replace_i0_v5.sh)

这条链现在已经改成默认走本地 `snapshot` 缓存，不再依赖在线 HuggingFace repo 解析。默认缓存路径包括：

- `TrajectoryCrafter/TrajectoryCrafter`
- `tencent/DepthCrafter`
- `stabilityai/stable-video-diffusion-img2vid-xt`
- `alibaba-pai/CogVideoX-Fun-V1.1-5b-InP`

当前已验证成功的输出：

- `work_dirs/trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1256_inserted/gen.mp4`
- `work_dirs/trajectorycrafter_preview24_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1345_inserted/gen.mp4`
- `work_dirs/trajectorycrafter_preview24_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1345_inserted/viz.mp4`
- `work_dirs/trajectorycrafter_max48_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1348_inserted/gen.mp4`
- `work_dirs/trajectorycrafter_max48_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1348_inserted/viz.mp4`

其中当前最值得先看的，是 `48` 帧这版：

- `work_dirs/trajectorycrafter_max48_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1348_inserted/gen.mp4`
- `work_dirs/trajectorycrafter_max48_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1348_inserted/render.mp4`
- `work_dirs/trajectorycrafter_max48_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1/20260403_1348_inserted/viz.mp4`

直接复跑 `12` 帧 smoke：

```bash
bash scripts/run_trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen.sh
```

跑 `24` 帧 preview：

```bash
VIDEO_LENGTH=24 \
OUT_DIR=work_dirs/trajectorycrafter_preview24_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1 \
bash scripts/run_trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen.sh
```

跑当前上限的 `48` 帧 preview：

```bash
VIDEO_LENGTH=48 \
OUT_DIR=work_dirs/trajectorycrafter_max48_mesh_insert_anchor1_pix2gestalt_texgen_fit_v1 \
bash scripts/run_trajectorycrafter_smoke_mesh_insert_anchor1_pix2gestalt_texgen.sh
```

注意：

- `TrajectoryCrafter` 当前这版模型有硬限制：`video_length < 49`
- 所以 `60` 帧会报错，不是环境问题，而是静态 positional embedding 限制
- 如果要处理完整 `60` 帧，需要改成滑窗两段跑，或者换别的视频模型

入口脚本：

- [run_hunyuan_full_textured_instance144.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_hunyuan_full_textured_instance144.sh)

这条链会直接拿当前 `pix2gestalt` 补全图重跑：

- `Hunyuan3D-2` full shape：`hunyuan3d-dit-v2-0`
- `Hunyuan3D Paint`：`hunyuan3d-paint-v2-0`

直接复跑：

```bash
bash scripts/run_hunyuan_full_textured_instance144.sh
```

## 说明

- 本工程默认把各个开源仓库放在单独目录中，不强行合并它们的依赖，避免环境相互污染。
- 目前的主线是 HorizonForge 的 paper-faithful reimplementation，不是 HorizonForge 官方代码复现，因为官方代码尚未公开。

## 历史记录：非官方替代路径

下面这条 `street_gaussians` 路径只是早期为了验证“轨迹编辑 -> 高斯重渲染”闭环而保留的历史记录。它不是 HorizonForge 官方方法，也不是当前主线。

Entry point:

```bash
QT_QPA_PLATFORM=offscreen \
PYTHONUNBUFFERED=1 \
PYTHONPATH=src \
/home/lizhicheng/miniconda3/envs/uniscene_118/bin/python \
  -m horizonforge_repro.run.render_street_gaussians_edit \
  --street_gaussians_root /home/lizhicheng/wkn/street_gaussians \
  --config /home/lizhicheng/wkn/street_gaussians/configs/example/waymo_train_002.yaml \
  --edit_json /home/lizhicheng/wkn/HorizonForge/examples/waymo_train_002_track4_lane_shift.json \
  --camera_ids 0 \
  --max_frames 60 \
  --out_dir /home/lizhicheng/wkn/HorizonForge/outputs/waymo_train_002_track4_lane_shift_cam0_60f_v3
```

Verified output:

- `/home/lizhicheng/wkn/HorizonForge/outputs/waymo_train_002_track4_lane_shift_cam0_60f_v3/color.mp4`
- 60 frames
- 1600x1072
- 24 FPS

Notes:

- The current wrapper is not the official HorizonForge implementation.
- This path edits the tracked object motion inside `street_gaussians` and renders
  a HorizonForge-like controllable Gaussian scene.
- `street_gaussians` still prints `colmap: not found` during dataset
  initialization in this environment, but rendering succeeds with the existing
  local checkpoint and processed scene.
