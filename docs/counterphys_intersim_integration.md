# CounterPhys 接入 InterSim 的当前判断

## 为什么选 InterSim

我们当前最核心的问题不是渲染，而是“插入一辆车之后，原场景车辆如何响应”。InterSim 的任务定义更接近这个需求：它做闭环 interactive traffic simulation，重点是 controlled/ego agent 带来新冲突时，environment agents 通过 relation prediction / rule planning 做让行、停车或继续行驶。

相比之下，我们当前的 Wayformer response 只是条件轨迹预测原型，虽然输入里有插入车轨迹，但监督来自原始 Waymo 场景，缺少真正 counterfactual 插入后的响应标签。因此它可以作为 baseline，不适合作为主线。

## InterSim 的任务输入输出

输入：

- Waymo 或 NuPlan 场景字典。
- controlled/ego agent 当前状态和计划轨迹。
- environment agents 的历史/当前状态。
- road graph、traffic light、route、goal points。
- relation / marginal / guided trajectory predictor。

输出：

- 闭环 rollout 后的所有 agent 轨迹。
- agent action 标签，例如 `stop`、`yield`、`controlled`。
- 关系预测和冲突对。
- collision、progress、jerk 等指标。

和 CounterPhys 的映射：

- `target_agent.world_positions_xyz` 对应 InterSim 的 controlled/ego future plan。
- `neighbors[*].history_positions_xyz` 对应 environment agents 的历史状态。
- `neighbors[*].original_positions_xyz` 对应环境车原始 playback/default future。
- InterSim env planner 输出应替代我们当前 `neighbors[*].predicted_positions_xyz`。

## 当前本地状态

已经拉到本地：

- `third_party/InterSim`
- `third_party/ProSim`
- `third_party/TrafficBotsV1.5`
- `third_party/waymax`

InterSim 当前阻塞：

- 本地没有 WOMD `tfexample.tfrecord` 文件，不能直接跑官方 `sim.py` 的 Waymo dataloader。
- README 里的 Google Drive 权重链接通过 `gdown` 暂时取不到目录信息。
- InterSim 默认配置引用的 M2I 权重缺失：
  - `guilded_m_pred/pretrained/LowSpeedGoalDn.model.30.bin`
  - `marginal_prediction/pretrained/8S.raster.maskNonInfFilterSteadyP5.Loopx10.0410.model.9.bin`
  - `relation_predictor/pretrained/infPred.NoTail.timeOffset.loopx2.IA.v2x.NonStop20.noIntention.0424.model.60.bin`
- repo 里只有一个小的 relation 文件 `simulator/pred_relations.dict.eval.model.14.bin.2021-07-15-04-15-32`，它不是完整默认配置需要的三套 M2I 权重。

## 接入路线

短期路线：

- 先写 CounterPhys -> InterSim 的接口检查和数据映射。
- 用现有 forecast JSON 明确 target/neighbor 的轨迹输入输出。
- 如果官方 InterSim 权重暂时拿不到，先把 InterSim 的“冲突检测 + 让行/停车/恢复”逻辑抽成 CounterPhys adapter。

中期路线：

- 下载 WOMD tfexample 和 M2I 权重。
- 跑通 InterSim 官方 `python sim.py --max_scenarios 5`。
- 将插入车轨迹接成 custom controlled/ego planner。
- 将 InterSim 输出转回 CounterPhys forecast JSON，再交给 OmniRe 渲染。

长期路线：

- InterSim / ProSim 作为正式交互响应 baseline。
- CounterPhys 的创新放在 partial-control、target-conditioned response 和 physics-aware rendering，而不是只做普通 trajectory prediction。

## 当前检查入口

运行：

```bash
bash scripts/run_counterphys_intersim_inspect.sh
```

输出：

- `work_dirs/counterphys_intersim_integration_v1/intersim_candidate_summary.txt`
- `work_dirs/counterphys_intersim_integration_v1/intersim_candidate_mapping.json`
- `work_dirs/counterphys_intersim_integration_v1/intersim_candidate_overview.png`

## 当前 InterSim-lite 结果

由于官方 InterSim 还缺 WOMD `tfexample.tfrecord` 和三套 M2I 权重，当前先落地的是 `InterSim-lite` adapter。它不是官方 InterSim 模型，而是把 InterSim 的冲突检测、让行、停车、恢复思路抽成一个可直接接 CounterPhys forecast JSON 的短期基线。

生成响应：

```bash
OUTPUT_DIR=work_dirs/counterphys_intersim_lite_turn_left_v2_strong \
INFLUENCE_DISTANCE_M=16.0 \
HOLD_FRAMES=18 \
RESUME_SPEEDUP=1.5 \
PYTHONPATH=src \
bash scripts/run_counterphys_intersim_lite_response.sh
```

输出：

- `work_dirs/counterphys_intersim_lite_turn_left_v2_strong/forecast_intersim_lite.json`
- `work_dirs/counterphys_intersim_lite_turn_left_v2_strong/trajectory_preview_intersim_lite.png`

渲染命令需要使用 mid-clip 帧段，否则 forecast 的 `frame_indices=50..109` 会和渲染默认抽样帧不匹配：

```bash
FORECAST_JSON=$PWD/work_dirs/counterphys_intersim_lite_turn_left_v2_strong/forecast_intersim_lite.json \
OUT_DIR=$PWD/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_insert_turn_left_intersim_lite_v2_strong \
TARGET_FRAMES=60 \
NOVEL_TARGET_FRAMES=199 \
TRAJ_SLICE_START=50 \
TRAJ_SLICE_END=110 \
bash scripts/run_counterphys_render_scene23_insertion.sh
```

渲染输出：

- `work_dirs/official_omnire/scene23_full_30k_v2/counterphys_insert_turn_left_intersim_lite_v2_strong/compare.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/counterphys_insert_turn_left_intersim_lite_v2_strong/inserted.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/counterphys_insert_turn_left_intersim_lite_v2_strong/mesh_only.mp4`
- `work_dirs/official_omnire/scene23_full_30k_v2/counterphys_insert_turn_left_intersim_lite_v2_strong/manifest.json`

这版已核验：

- `compare.mp4`: `1920x640`, `60` 帧, `24 FPS`
- `inserted.mp4`: `960x640`, `60` 帧, `24 FPS`
- `manifest.json` 中 `frame_indices` 为 `50..109`
- 首帧 `mesh_mask_000.png` 非空

当前 InterSim-lite 邻车响应：

- `id=5`: `intersim_lite_yield_stop_resume`
- `id=1`: `intersim_lite_keep`
- `id=4`: `intersim_lite_keep`
- `id=3`: `intersim_lite_yield_stop_resume`
- `id=9`: `intersim_lite_yield_stop_resume`

这版用于检验“InterSim 式交互响应能否接到 OmniRe 渲染链”。它不能替代官方 InterSim / ProSim 作为正式模型结果。
