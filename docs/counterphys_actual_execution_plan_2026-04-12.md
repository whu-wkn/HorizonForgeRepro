# CounterPhys 实际实施计划整理（截至 2026-04-12）

## 目的

这份文档用于把仓库里分散的“计划文档”“执行日志”“当前 CounterPhys 主线文档”整理成一份统一视图，回答三个问题：

1. 旧文档里原本计划做什么；
2. 到 `2026-04-12` 为止实际已经做到了什么；
3. 当前真正应该继续推进的下一步是什么。

这不是重新发明一套新路线，而是对现有文档和代码状态做一次对齐。

## 信息来源

本整理主要依据以下文档：

- `README.md`
- `TECHNICAL_IMPLEMENTATION_PLAN.md`
- `DETAILED_IMPLEMENTATION_GUIDE.md`
- `IMPLEMENTATION_CHECKLIST.md`
- `IMPLEMENTATION_LOG.md`
- `docs/counterphys_problem_statement.md`
- `docs/counterphys_baseline_pipeline.md`
- `docs/counterphys_partial_control_protocol.md`
- `docs/counterphys_forecasting_prototype.md`
- `docs/counterphys_forecast_conditioned_rendering.md`
- `docs/counterphys_learned_forecasting_baseline.md`
- `docs/counterphys_language_control_bridge.md`
- `docs/counterphys_intersim_integration.md`
- `docs/intersim_official_weights_status.md`
- `docs/scene23_vehicle_asset_bank.md`

同时核对了当前仓库里的脚本、源码和 `work_dirs/` 产物目录，避免把“只写在计划里但未落地”的内容误记为已完成。

## 一句话结论

仓库里确实存在“带时间和步骤的具体实施计划”，但那份计划属于较早期的总工程方案，主线是：

`mesh -> gaussian / physics-aware predictor / fusion / evaluation`

到 `2026-04-12`，仓库实际已经演化到另一条更具体的主线：

`OmniRe scene23 底座 -> vehicle mesh harvesting -> partial-control forecasting -> forecast-conditioned rendering -> learned response baseline / InterSim-lite`

因此，当前最可靠的做法不是继续照抄早期 Phase 计划，而是把它视为历史规划，再以 CounterPhys 文档和现有脚本为准推进。

## 文档里明确写出的时间计划

### 1. 早期总计划

早期总计划出现在：

- `TECHNICAL_IMPLEMENTATION_PLAN.md`
- `DETAILED_IMPLEMENTATION_GUIDE.md`
- `IMPLEMENTATION_CHECKLIST.md`

它们给出了两种时间口径：

1. 月度/周度口径
   - Month 1: `Mesh->Gaussian` + 基础预测器
   - Month 2: 完整预测器 + 场景融合器
   - Month 3: 系统集成 + 优化
   - Month 4: 评测与实验

2. 按天口径
   - 环境准备：`1天`
   - 模块1 `Mesh->Gaussian`：`3-5天`
   - 模块2 `物理感知预测器`：`5-7天`
   - 模块3 `场景融合器`：`3-5天`
   - 模块4 `评测系统`：`2-3天`
   - 系统集成：`2-3天`
   - 总计：`15-23天`

### 2. 明确出现的历史日期

文档里明确可定位的时间点有：

- `2025-04-10`
  - `IMPLEMENTATION_LOG.md` 记录项目开始；
  - 旧 Phase 1 `Mesh->Gaussian` 在日志里标为当日完成。
- `2026-03-29`
  - `README.md` 写明截至该日 HorizonForge 官方 repo 和 checkpoint 仍未公开，因此本工程采取 paper-faithful reimplementation 路线。
- `2026-04-05`
  - 当前 CounterPhys 主线文档大多反映到这个时间点的状态；
  - 包括 forecasting、forecast-conditioned rendering、language bridge、InterSim 排查等。
- `2026-04-12`
  - 本文整理日期；
  - 已核对脚本、源码和关键 `work_dirs` 产物是否存在。

## 旧计划与当前仓库状态的对应关系

### A. 旧计划中已真实落地的部分

#### A1. Mesh 到 Gaussian 的 Phase 1

状态：`已完成，但已退居次要路线`

证据：

- 源码存在：
  - `src/horizonforge_repro/hybrid/mesh_to_gaussian.py`
  - `src/horizonforge_repro/hybrid/gaussian_renderer.py`
- `IMPLEMENTATION_LOG.md` 明确记录：
  - `2025-04-10` 完成旧 Phase 1
  - `mesh_to_gaussian` 和 `gaussian_renderer` 已实现并测试

备注：

- 这条线没有消失，但从当前 CounterPhys 主线看，它已经不是最核心的推进方向。
- 当前 repo 的主体实验并不是围绕 mesh 转 gaussians，而是围绕 OmniRe scene23、mesh insertion、forecasting 和 response modeling。

#### A2. 旧计划中的“预测器”目标，被更实际的 CounterPhys forecasting 替代

状态：`已部分实现，但实现形式已和旧计划不同`

旧计划原意：

- 做一个 `physics-aware predictor`
- 甚至规划了独立目录：
  - `src/horizonforge_repro/forecasting/physics_aware`
  - `scripts/train_physics_aware_forecaster.sh`

当前实际情况：

- 上述目录和脚本在仓库中不存在。
- 但实际已经落地了更具体的 CounterPhys forecasting 代码：
  - `src/horizonforge_repro/run/forecast_counterphys_sparse_control.py`
  - `src/horizonforge_repro/forecasting/counterphys_autobot.py`
  - `src/horizonforge_repro/forecasting/counterphys_wayformer_response.py`
  - `src/horizonforge_repro/forecasting/counterphys_wayformer_official.py`
  - 以及对应训练/应用脚本。

结论：

- “预测器”这个大方向没有放弃；
- 只是实现路线从早期抽象的 `physics_aware` 模块，演化成了面向 `CounterPhys partial-control` 的一组具体 baseline。

### B. 旧计划中未落地或已明显偏离的部分

#### B1. 独立 `fusion` 模块

状态：`未按旧计划实施`

核对结果：

- 缺失 `src/horizonforge_repro/fusion`
- 缺失旧计划里对应的测试入口

判断：

- 这部分能力并不是完全没有，而是被整合进当前的 mesh insertion / render pipeline 中，以接地、阴影、羽化等参数方式出现。
- 因此不应再把“先补齐 fusion 目录”当作当前第一优先级。

#### B2. 独立 `evaluation` 模块

状态：`未按旧计划实施`

核对结果：

- 缺失 `src/horizonforge_repro/evaluation`
- 缺失 `scripts/run_full_evaluation.sh`

判断：

- 当前文档里仍然讨论评测指标，但尚未形成旧计划那种独立评测框架。
- 现在更现实的优先级是先把 benchmark 子集和 `oracle vs partial-control` 对比跑顺，再决定评测代码如何沉淀。

#### B3. 端到端通用脚本

状态：`未按旧计划实施`

核对结果：

- 缺失 `scripts/test_end_to_end.sh`

判断：

- 当前 repo 不是没有端到端链路，而是通过一组 task-specific 脚本串起来：
  - `run_counterphys_forecast_scene23_insertion.sh`
  - `run_counterphys_render_scene23_insertion.sh`
  - `run_counterphys_from_text_scene23.sh`
  - `run_counterphys_intersim_lite_response.sh`

## 当前真正的主线实施计划

下面这部分不是早期旧计划，而是根据当前文档、代码和产物整理出的“截至 2026-04-12 的统一主线”。

### Phase 0：基础可运行场景底座

状态：`已完成`

目标：

- 使用官方 `DriveStudio / OmniRe` 路径，得到稳定可复用的 `scene23` 场景 checkpoint。

已落地内容：

- Waymo `scene23` 官方预处理
- OmniRe 场景训练
- checkpoint 与 novel-view 视频输出

关键证据：

- `work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth`
- `scripts/run_drivestudio_omnire_scene23.sh`

文档来源：

- `README.md`
- `docs/counterphys_baseline_pipeline.md`

### Phase 1：车辆 mesh harvesting 与资产库

状态：`已完成基础版本`

目标：

- 把 `scene23` 里的车辆整理成可复用 mesh 资产；
- 为插入、替换、移动等编辑提供稳定资产。

已落地内容：

- `pix2gestalt -> Hunyuan3D` harvesting orchestration
- best-input / best-shape 路线总结
- `scene23` 车辆资产库

关键证据：

- `scripts/run_vehicle_mesh_harvest.sh`
- `scripts/run_hunyuan_best_mesh.sh`
- `work_dirs/scene23_vehicle_asset_bank_loose_v1/vehicle_mesh_manifest.json`

文档来源：

- `README.md`
- `docs/scene23_vehicle_asset_bank.md`

### Phase 2：OmniRe 上的统一 mesh insertion 基线

状态：`已完成`

目标：

- 在固定的 scene23 OmniRe checkpoint 上，建立可重复的车辆插入与可视化基线。

已落地内容：

- synthetic motion insertion
- mesh replacement / object removal
- 一组固定参数与统一输出目录

关键证据：

- `scripts/run_omnire_mesh_insertion_scene23_synthetic_motion.sh`
- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_insert_synthetic_motion_...`

文档来源：

- `docs/counterphys_baseline_pipeline.md`

### Phase 3：CounterPhys 第一版任务定义

状态：`已完成`

目标：

- 把任务明确限定为：
  - `partial-control`
  - `vehicle insertion`
  - 只预测目标车与最近 `K` 个邻车

已落地内容：

- 研究问题定义
- partial-control protocol
- scene23 协议样例

关键证据：

- `docs/counterphys_problem_statement.md`
- `docs/counterphys_partial_control_protocol.md`
- `examples/counterphys_scene23_insertion_sparse_control.json`

### Phase 4：Sparse-control forecasting 原型

状态：`已完成 rule-based prototype`

目标：

- 从 `稀疏控制点` 自动补全目标车未来；
- 预测最近邻车的响应式未来；
- 产出标准化 `forecast.json`。

已落地内容：

- target dense future 插值
- yaw / speed 推断
- top-k 邻车选择
- rule-based `yield_slowdown`
- `forecast.json`、`summary.json`、BEV preview

关键证据：

- `src/horizonforge_repro/run/forecast_counterphys_sparse_control.py`
- `scripts/run_counterphys_forecast_scene23_insertion.sh`
- `work_dirs/counterphys_forecast_scene23_insertion_v1/forecast.json`

文档来源：

- `docs/counterphys_forecasting_prototype.md`

### Phase 5：Forecast-conditioned insertion rendering

状态：`已完成第一版闭环`

目标：

- 把 `forecast.json` 直接接回当前渲染链；
- 形成：
  - `partial control -> forecast -> edited video`

已落地内容：

- target forecast 驱动插入车逐帧 pose
- neighbor forecast 临时覆盖邻车位置
- compare / inserted / original / mesh_only 视频输出

关键证据：

- `src/horizonforge_repro/run/render_omnire_mesh_replacement.py`
- `scripts/run_counterphys_render_scene23_insertion.sh`
- `work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/compare.mp4`

文档来源：

- `docs/counterphys_forecast_conditioned_rendering.md`

### Phase 6：Learned forecasting baselines

状态：`进行中`

目标：

- 用 learned predictor 替换 rule-based neighbor response；
- 从“接口占位”升级到“可训练 baseline”。

已落地内容：

- `AutoBot / UniTraj` baseline
- Wayformer response baseline
- official Wayformer 方向的训练/应用脚本

关键证据：

- `src/horizonforge_repro/forecasting/counterphys_autobot.py`
- `src/horizonforge_repro/forecasting/counterphys_wayformer_response.py`
- `src/horizonforge_repro/forecasting/counterphys_wayformer_official.py`
- `src/horizonforge_repro/run/train_counterphys_autobot.py`
- `src/horizonforge_repro/run/train_counterphys_wayformer_response.py`
- `src/horizonforge_repro/run/train_counterphys_wayformer_official.py`
- `work_dirs/counterphys_autobot_scene23_v2`
- `work_dirs/counterphys_wayformer_official_scene23_v1`

当前性质：

- 已经不是“待开始”；
- 但还不是文档中想要的最终 `target-conditioned counterfactual response predictor`。

文档来源：

- `docs/counterphys_learned_forecasting_baseline.md`

### Phase 7：语言控制桥接层

状态：`已完成接口原型`

目标：

- 把自然语言意图转成统一的 sparse-control protocol JSON；
- 为未来替换成真实 language trajectory 模型保留接口。

已落地内容：

- text -> protocol JSON
- 与当前 forecast/render 链兼容

关键证据：

- `src/horizonforge_repro/run/lang_to_counterphys_sparse_control.py`
- `scripts/run_counterphys_from_text_scene23.sh`
- `work_dirs/counterphys_language_scene23_v1`

文档来源：

- `docs/counterphys_language_control_bridge.md`

### Phase 8：InterSim / ProSim 交互响应接入

状态：`官方模型阻塞，lite 版本已完成`

目标：

- 引入更贴近“插入一辆车后其他车如何响应”的交互式仿真/响应模型。

已落地内容：

- InterSim candidate inspect
- InterSim-lite adapter
- InterSim-lite 输出接回 OmniRe 渲染链

关键证据：

- `src/horizonforge_repro/run/inspect_counterphys_intersim_candidate.py`
- `src/horizonforge_repro/run/apply_counterphys_intersim_lite_response.py`
- `scripts/run_counterphys_intersim_inspect.sh`
- `scripts/run_counterphys_intersim_lite_response.sh`
- `work_dirs/counterphys_intersim_lite_turn_left_v2_strong`

明确阻塞：

- 官方 InterSim / M2I 权重缺失
- WOMD `tfexample.tfrecord` 缺失
- Google Drive 链接匿名访问不可用

文档来源：

- `docs/counterphys_intersim_integration.md`
- `docs/intersim_official_weights_status.md`

## 当前状态总表

| 模块 | 当前状态 | 说明 |
| --- | --- | --- |
| OmniRe scene23 底座 | 已完成 | 当前所有实验默认底座 |
| mesh harvesting | 已完成基础版 | 已有 best mesh 路线和资产库 |
| synthetic insertion baseline | 已完成 | 当前冻结基线可复跑 |
| partial-control 任务定义 | 已完成 | 第一版任务范围已固定 |
| sparse-control rule-based forecast | 已完成 | 已导出标准 forecast JSON |
| forecast-conditioned render | 已完成第一版 | 已形成视频闭环 |
| learned response baseline | 进行中 | 已有 AutoBot / Wayformer 系列 |
| language bridge | 已完成原型 | 接口已通 |
| InterSim 官方模型接入 | 阻塞 | 缺权重和 WOMD 数据 |
| InterSim-lite | 已完成原型 | 已能驱动渲染链 |
| old `fusion` module | 未按旧计划实施 | 能力分散在现有 render pipeline |
| old `evaluation` module | 未按旧计划实施 | 尚未沉淀成独立框架 |
| old `physics_aware` dir | 未按旧计划实施 | 被具体 CounterPhys baselines 替代 |

## 从现在开始的具体实施顺序

这一部分是基于当前状态整理出的“继续推进时该怎么排”，不是旧文档原封不动的日历。

### Step 1：冻结第一版 benchmark 子集

状态：`下一优先级`

要做什么：

- 从 scene23 或少量场景中固定 `20~30` 个高质量 insertion case；
- 每个 case 固定：
  - 插入资产
  - 初始 pose
  - sparse control
  - 评测邻车 ID
- 避免后续每次实验都换 case。

依据：

- `docs/counterphys_partial_control_protocol.md`
- `docs/counterphys_problem_statement.md`

### Step 2：把当前 render baseline 补到可对比论文基线

状态：`下一优先级`

要做什么：

1. 给 neighbor response 补 orientation update；
2. 导出 `edited_background.mp4`；
3. 建立第一版 `oracle vs partial-control` 对比；
4. 固定 render manifest 和可视化对比模板。

依据：

- `docs/counterphys_forecast_conditioned_rendering.md`

### Step 3：在 learned baselines 中选出主力版本

状态：`高优先级`

要做什么：

- 不再同时平推多个 predictor；
- 从以下几条线中选一条作为“近期主 baseline”：
  - rule-based
  - AutoBot
  - Wayformer response
  - official Wayformer target-conditioned variant
  - InterSim-lite
- 统一输出格式、命名和可视化对比。

原因：

- 当前 `work_dirs` 下已有多个变体，但如果不冻结主 baseline，实验会持续分叉。

### Step 4：把“邻车响应”从普通 forecasting 明确推进到 counterfactual response

状态：`核心研究任务`

要做什么：

- 把“目标车未来轨迹”作为显式条件输入；
- 预测邻车响应未来；
- 替换当前简单 rule-based 或常规 forecasting 占位逻辑。

说明：

- 这一步才真正对应 CounterPhys 的论文核心贡献；
- 也是当前文档反复强调的主线。

依据：

- `docs/counterphys_trajectory_interaction_plan.md`
- `docs/counterphys_learned_forecasting_baseline.md`

### Step 5：决定是否继续追官方 InterSim / ProSim

状态：`阻塞后待决策`

要做什么：

- 如果能补齐官方权重和 WOMD 数据，继续做正式接入；
- 如果短期拿不到，就把 InterSim-lite 当作行为先验 baseline，不再等待。

说明：

- 这是资源可得性问题，不是代码结构问题；
- 当前不应让它卡住主线。

### Step 6：最后再考虑旧计划里的 `fusion/evaluation` 独立化

状态：`低优先级`

要做什么：

- 在 benchmark 和主 baseline 稳定后，再决定是否补齐：
  - 独立 `evaluation` 模块
  - 独立 `fusion` 目录
  - 通用 `test_end_to_end.sh`

原因：

- 这些在论文工程化阶段有价值；
- 但当前最短板仍是 benchmark 冻结、response baseline 冻结，以及正式比较协议。

## 建议作为当前唯一权威路线的版本

如果从今天开始继续推进，建议以这条链路作为唯一权威主线：

1. 固定 `scene23_full_30k_v2` 为场景底座；
2. 固定 `vehicle insertion under partial control` 为第一版任务；
3. 固定一套 benchmark 子集和协议 JSON；
4. 固定一条主 response baseline；
5. 固定 `forecast -> render -> compare video` 的统一输出；
6. 在此基础上再做 `oracle vs partial-control` 和 `rule vs learned vs intersim-lite` 比较。

## 不建议再作为主线的内容

以下内容当前不建议再单独作为主线推进：

- 单独把 `mesh->gaussian` 做成论文主贡献；
- 单独补齐旧规划里的 `fusion` 目录；
- 在 benchmark 未冻结前就先做完整独立 `evaluation` 框架；
- 继续无限扩张 mesh / texgen / render 参数搜索而不冻结实验协议。

## 最终结论

仓库里确实“有一份具体实施计划”，甚至有按小时、按天、按周拆解的版本；但那是较早期的总工程规划。

到 `2026-04-12`，实际可执行、且与当前代码一致的统一实施计划应当理解为：

`scene23 底座 -> mesh 资产 -> partial-control protocol -> forecast baseline -> forecast-conditioned rendering -> learned / intersim-lite response baseline -> benchmark 与比较实验`

后续所有工作，建议都围绕这条链路推进，而不是回到旧文档里补齐那些当前并不存在的占位目录。
