# CounterPhys 基线管线

## 目标
本基线文档用于冻结当前已经稳定跑通的三维编辑底座，作为后续 CounterPhys 所有方法实验的统一出发点。

这条基线的角色不是论文最终方法，而是：

- 一个可重复的可编辑场景底座；
- 一个可重复的车辆插入与运动生成入口；
- 一个后续 forecasting / physics-aware 模块都可以直接接上的实验平台。

## 当前冻结的基线设定

### 1. 场景底座
使用 `DriveStudio / OmniRe` 官方训练得到的 scene 23 checkpoint：

- checkpoint：
  [checkpoint_final.pth](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth)
- config：
  [config.yaml](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/config.yaml)

这版是当前本地最稳定、质量最高的 OmniRe 场景结果，后续所有实验都默认基于它进行。

### 2. 插入资产
当前冻结使用的插入车辆 mesh 为高分辨率 texgen 版本：

- mesh：
  [instance144_highres_sam_texgen.glb](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance144_highres_sam_texgen_v1/instance144_highres_sam_texgen.glb)

该 mesh 的输入来自：

- 原始车辆 crop：
  [crop_rgb.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/instance144_best_crop/crop_rgb.png)
- 高分辨率 Hunyuan 输入：
  [mesh_input_rgba.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance144_highres_sam_texgen_v1/mesh_input_rgba.png)

### 3. 统一插入脚本
当前统一入口脚本为：

- [run_omnire_mesh_insertion_scene23_synthetic_motion.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_omnire_mesh_insertion_scene23_synthetic_motion.sh)

该脚本负责：

- 加载 OmniRe checkpoint；
- 在场景中插入一个 mesh；
- 给该 mesh 一个 synthetic motion；
- 输出原视频、插入视频、对比视频与调试中间量。

## 当前推荐的冻结参数
当前推荐使用以下参数，作为 CounterPhys 第一阶段实验的固定基线：

- `scene backbone`：`scene23_full_30k_v2`
- `mesh_path`：`instance144_highres_sam_texgen.glb`
- `anchor_instance_id`：`1`
- `traj_type`：`front_center_interp`
- `target_frames`：`60`
- `fps`：`24`
- `mesh_pre_rotate_xyz_deg`：`[90, 0, 0]`
- `mesh_yaw_offset_deg`：`180`
- `mesh_scale_mode`：`fit`
- `insert_local_offset`：`[-8, 3, 0]`
- `synthetic_local_velocity`：`[-3.0, 0.0, 0.0]`

物理融合相关默认参数：

- `contact_band_height`：`6`
- `shadow_dx`：`10`
- `shadow_dy`：`6`
- `shadow_dilate`：`8`
- `shadow_blur`：`10`
- `shadow_strength`：`0.42`
- `edge_feather_radius`：`4`

## 当前冻结输出
当前最推荐作为“统一基线输出”的结果目录是：

- [mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward)

其中包含：

- 对比视频：
  [compare.mp4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward/compare.mp4)
- 插入结果：
  [inserted.mp4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward/inserted.mp4)
- 首帧合成：
  [composite_000.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward/debug_frames/composite_000.png)
- manifest：
  [manifest.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward/manifest.json)

## 当前基线已经输出的中间量
当前基线不是只输出最终视频，还会输出一组后续可直接用于 CounterPhys 的中间量：

- 原始背景图
- mesh 渲染图
- mesh mask
- replacement mask
- contact mask
- shadow alpha
- feather alpha

这些文件都在：

- [debug_frames](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward/debug_frames)

它们分别可以作为：

- 物理合理性分析的输入；
- 后续 physics-aware rendering 的监督信号；
- 视频细化模块的条件输入。

## 一键复跑方式
如果要复跑当前冻结基线，可以直接使用：

```bash
SYNTHETIC_LOCAL_VX=-3.0 \
SHADOW_STRENGTH=0.42 \
SHADOW_BLUR=10 \
SHADOW_DILATE=8 \
EDGE_FEATHER_RADIUS=4 \
OUT_DIR=/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_60f_highres_texgen_v4b_forward \
TARGET_FRAMES=60 \
MESH_PATH=/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance144_highres_sam_texgen_v1/instance144_highres_sam_texgen.glb \
MESH_PRE_ROTATE_X_DEG=90 \
MESH_PRE_ROTATE_Y_DEG=0 \
MESH_PRE_ROTATE_Z_DEG=0 \
MESH_YAW_OFFSET_DEG=180 \
bash /home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_omnire_mesh_insertion_scene23_synthetic_motion.sh
```

## 这条基线接下来承担什么角色
这条基线后续承担三种角色：

1. CounterPhys 的可编辑渲染底座
2. forecasting 模块的下游可视化与物理检查平台
3. physics-aware rendering / refinement 的比较基线

## 当前基线的已知局限
该基线已经可用，但还不是论文最终方法：

- 周围车辆的未来响应目前不是预测得到，而是沿用原场景；
- 插入车辆的未来运动目前是 synthetic motion，不是 forecasting 输出；
- 当前仍然没有视频级 refinement；
- 插入资产的纹理仍不够完全忠于输入图像。

因此，后续 CounterPhys 的主要增量应当建立在这条基线之上，而不是重新推翻这条基线。

## 下一步建议
在这条基线冻结后，优先做以下两件事：

1. 定义一种明确的部分控制输入形式；
2. 先实现目标车辆和邻近车辆的未来响应预测模块。
