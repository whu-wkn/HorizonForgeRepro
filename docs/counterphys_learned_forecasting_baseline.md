# CounterPhys Learned Forecasting Baseline

## 目标

用现成开源 forecasting backbone 替换当前 rule-based `hold/resume` 响应逻辑，先跑通一个可训练、可导出预测结果的 learned predictor 原型。

当前选择的 backbone 是 `UniTraj / AutoBot`，原因是：

- 框架完整，训练与评估入口清晰
- 可以直接复用其多模态轨迹预测头
- 对输入要求相对简单，便于快速适配我们导出的 `interaction samples`

## 已完成内容

### 1. 接入开源 backbone

- 仓库：
  - `third_party/UniTraj`
- 为了避免其初始化时强依赖全部 dataset/model 子模块，已做本地懒加载修正：
  - `third_party/UniTraj/unitraj/datasets/__init__.py`
  - `third_party/UniTraj/unitraj/models/__init__.py`

### 2. CounterPhys 数据适配

新增：

- `src/horizonforge_repro/forecasting/counterphys_autobot.py`

功能：

- 直接读取 `work_dirs/counterphys_interactions_scene23_v1/samples.json`
- 将单个 interaction sample 转为 AutoBot 所需张量：
  - `obj_trajs`
  - `obj_trajs_mask`
  - `map_polylines`
  - `map_polylines_mask`
  - `center_gt_trajs`
  - `center_gt_trajs_mask`
  - `track_index_to_predict`
- 目标车固定放在 agent slot `0`
- 邻车按导出顺序填到剩余 slots
- 额外构造一条简单 centerline polyline 作为最小 map 输入

### 3. 最小训练脚本

新增：

- `src/horizonforge_repro/run/train_counterphys_autobot.py`
- `scripts/run_counterphys_autobot_scene23.sh`

功能：

- 用 `AutoBotEgo` 直接训练
- 不走 UniTraj 原生 Hydra / ScenarioNet 管线
- 直接用我们导出的 samples 做 train / val split
- 导出：
  - `best_autobot.pt`
  - `train_summary.json`
  - `val_predictions_epochXX.json`

## 已跑结果

### smoke

目录：

- `work_dirs/counterphys_autobot_scene23_smoke_v1`

配置：

- train: `128`
- val: `32`
- epoch: `1`

结果：

- `minADE = 2.2108`
- `minFDE = 2.3266`

### scene23 全样本短训练

目录：

- `work_dirs/counterphys_autobot_scene23_v2`

配置：

- train: `1407`
- val: `351`
- epoch: `3`
- batch size: `64`

结果：

- epoch 1:
  - `minADE = 0.6224`
  - `minFDE = 0.9761`
- epoch 2:
  - `minADE = 0.3309`
  - `minFDE = 0.6146`
- epoch 3:
  - `minADE = 0.3953`
  - `minFDE = 0.6832`

当前 best 是 `epoch 2`。

可视化：

- `work_dirs/counterphys_autobot_scene23_v2/prediction_preview_best.png`

## 当前意义

这一步证明了：

- 我们不需要从零造 forecasting backbone
- 现成开源模型可以快速接到 CounterPhys 的 interaction 数据上
- learned predictor 已经明显优于 rule-based 占位逻辑

## 当前限制

这条 baseline 还不是最终的 CounterPhys 交互预测模块，原因是：

- 当前模型预测的是“中心车辆未来”，不是显式“给定编辑目标未来后的邻车响应”
- 也就是说，它学到的是一般的多车 motion forecasting，不是 counterfactual response forecasting
- 目前还没有把“插入车未来轨迹”作为显式条件输入到邻车预测里

## 下一步

下一步要做的是：

1. 把当前 learned predictor 从“常规预测”升级成“forecast-conditioned response prediction”
2. 让插入车的目标未来轨迹作为条件输入
3. 预测邻车响应未来
4. 再接回当前渲染链，替换掉 rule-based `yield_hold_stopidx_x`
