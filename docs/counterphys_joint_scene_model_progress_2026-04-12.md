# CounterPhys Joint Scene Model：本轮实现与结果（2026-04-12）

## 本轮完成了什么

本轮不再沿用“单邻车 response predictor”，而是新增了一个真正的 scene-level conditional joint 模型链路：

- 数据集与模型：
  - `src/horizonforge_repro/forecasting/counterphys_joint_scene_model.py`
- 训练入口：
  - `src/horizonforge_repro/run/train_counterphys_joint_scene_model.py`
- 推理入口：
  - `src/horizonforge_repro/run/apply_counterphys_joint_scene_model.py`
- benchmark 接入：
  - `src/horizonforge_repro/run/run_counterphys_benchmark_scene23.py`
  - `examples/counterphys_scene23_benchmark_v1.json`

## 模型形式

当前模型是一个最小可行的 `conditional joint interaction model`：

- 输入：
  - target vehicle future condition
  - 多个邻车历史轨迹
- 中间：
  - 邻车 history GRU 编码
  - target future GRU 编码
  - agent-level Transformer 做联合交互编码
- 输出：
  - 所有邻车同时输出 future residual
  - 最终 future = CV baseline + learned residual

这条线已经满足：

- scene-level
- joint decoding
- target-conditioned
- 可直接接 `forecast.json`

## 训练数据

本轮直接使用已存在的场景级样本：

- `work_dirs/counterphys_interactions_scene23_798_v1/samples.json`

训练/验证划分结果：

- train: `1546`
- val: `386`

## 训练产物

训练目录：

- `work_dirs/counterphys_joint_scene_model_v1`

关键文件：

- 最优 checkpoint：
  - `work_dirs/counterphys_joint_scene_model_v1/best_joint_scene_model.pt`
- 最后 checkpoint：
  - `work_dirs/counterphys_joint_scene_model_v1/last_joint_scene_model.pt`
- 训练摘要：
  - `work_dirs/counterphys_joint_scene_model_v1/train_summary.json`
- 训练曲线：
  - `work_dirs/counterphys_joint_scene_model_v1/training_curves.png`
- 第 20 轮验证输出：
  - `work_dirs/counterphys_joint_scene_model_v1/val_predictions_epoch20.json`

## 定量结果

### 全量验证集

来自 `epoch 20`：

- Joint model:
  - `ADE = 0.1517`
  - `FDE = 0.3170`
- CV baseline:
  - `CV_ADE = 0.1395`
  - `CV_FDE = 0.3623`

解释：

- 整体 `ADE` 还没超过 CV
- 但整体 `FDE` 已经明显优于 CV

### 交互子集：`min_dist_to_target < 8m`

- Joint model:
  - `ADE = 0.1980`
  - `FDE = 0.4381`
- CV baseline:
  - `ADE = 0.2020`
  - `FDE = 0.5349`

结论：

- 在真正有交互的样本上，joint model 已经同时优于 CV 的 `ADE/FDE`

### 更强交互子集：`min_dist_to_target < 6m`

- Joint model:
  - `ADE = 0.1884`
  - `FDE = 0.3924`
- CV baseline:
  - `ADE = 0.2094`
  - `FDE = 0.5565`

结论：

- 在强交互样本上，提升更明显
- 尤其 `FDE` 优势较大

这说明当前模型已经开始学到“长期交互响应”，不是只在抄 CV

## 推理产物

已成功把 joint model 应用到一个真实 forecast case：

- 输入：
  - `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/forecast.json`
- 输出：
  - `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/forecast_joint_scene_model_v1.json`

这个输出里：

- `5` 个邻车都由 joint model 真正预测
- `joint_scene_model_meta.predicted_neighbor_count = 5`

## 可视化产物

已生成 trajectory I/O 可视化：

- joint model:
  - `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/joint_scene_model_viz/trajectory_io_overview.png`
  - `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/joint_scene_model_viz/trajectory_io_summary.txt`
- base:
  - `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/base_viz/trajectory_io_summary.txt`
- wayformer official:
  - `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/wayformer_official_viz/trajectory_io_summary.txt`

### 当前 qualitative 判断

在 `turn_left_midclip` 这个 case 上：

- joint model 对 `id 5 / id 1` 做了温和但真实的时序调整
- 相比 `wayformer_official`，joint model 更保守，不会对远处车做过猛漂移
- 它目前更像“局部、平滑的 joint replanning”，而不是激进改写全场交通流

## 渲染产物

joint model 已重新接回 OmniRe 渲染链，并成功产出完整视频。

稳定可用的环境是：

- `conda env: uniscene_118`
- `python 3.9`
- `torch 2.0.0+cu118`
- `gsplat 1.3.0`，带可用的 CUDA 扩展

当前稳定输出目录：

- `work_dirs/counterphys_forecast_scene23_insertion_turn_left_midclip_v1/render_joint_scene_model_v1_uniscene118_auto`

产物包括：

- `compare.mp4`
- `inserted.mp4`
- `original.mp4`
- `mesh_only.mp4`
- `edited_background.mp4`
- `manifest.json`

视频规格：

- `60` 帧
- `24 FPS`
- `1920x640`

## 渲染链修正

为了让 forecast-conditioned rendering 更稳定，本轮补了两件事：

1. `Python 3.8` 兼容
   - 在 `render_omnire_mesh_replacement.py` 中加入了 `from __future__ import annotations`
   - 这样 `drivestudio` 相关环境不会再被内置泛型类型注解卡住
2. forecast 时间轴自动对齐
   - 只要传入 `forecast_json`，渲染器就会优先读取 `forecast.frame_indices`
   - 并自动选择对应的 dataset frame，而不是再按 `target_frames` 做均匀抽样
   - 这样 `turn_left_midclip` 这类 `50:109` 的中段 case 不需要再手工传：
     - `NOVEL_TARGET_FRAMES=199`
     - `TRAJ_SLICE_START=50`
     - `TRAJ_SLICE_END=110`

## 当前状态

本轮已经完成：

- scene-level joint 模型训练
- joint forecast 推理
- interaction 轨迹可视化
- OmniRe 视频重渲染闭环

## 下一步建议

1. 给训练加 interaction-aware weighting
   - 进一步压低交互子集上的 FDE
2. 加 closed-loop short-horizon fine-tuning
   - 缓解 open-loop 与 rollout 之间的偏移
3. 把 `rule / wayformer_official / joint_scene_model` 三条线统一重渲
   - 在同一 case 上直接做视频和 interaction summary 对比
