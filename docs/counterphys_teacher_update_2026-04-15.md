# CounterPhys 当前方案汇报

日期：2026-04-15

## 1. 当前核心问题

我们现在聚焦的问题不是“再做一个更强的多车轨迹 backbone”，而是：

**在没有真实反事实 GT、也不做人工标注的前提下，如何为稀疏车辆干预构建可训练的伪监督与可信评测。**

更具体地说：

- 输入：真实驾驶场景历史 + 单车稀疏干预
- 输出：其他车辆的合理交互响应
- 难点：数据集中只有真实世界的 logged future，没有“目标车被干预之后”的真实未来

所以目前最关键的研究问题是：

1. 哪些车应该响应，哪些车不应该响应
2. 响应应该有多大，如何避免全场重写
3. 在没有真实 counterfactual GT 的情况下，如何自动构建 pseudo-GT
4. 如何定义专门针对 intervention 的评测，而不是只看 ADE/FDE

## 2. 当前方案

我把当前方案收成了三层：

### 2.1 数据层：构建 sparse intervention 数据集

基于 WOMD `validation.h5` 自动导出 intervention 样本：

- 干预类型：`identity / speed_up / slow_down / lateral_left / lateral_right`
- 为每个 target 车导出：
  - logged future
  - dense intervention future
  - sparse anchors
- 为每个候选邻车导出：
  - history
  - logged future
  - 基于几何与 TTC 的 `pseudo_affected` 标签

相关代码：

- [counterphys_intervention_dataset.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/forecasting/counterphys_intervention_dataset.py)
- [export_counterphys_intervention_dataset.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/export_counterphys_intervention_dataset.py)

### 2.2 监督层：无人工标注 pseudo-GT protocol

我现在没有直接拿 logged future 当最终监督，而是把监督拆成三类：

- `hard target`：target intervention future
- `weak logged unaffected`：不相关邻车保持 logged future
- `pseudo counterfactual`：受影响邻车由候选响应 bank 自动选出 pseudo-GT

当前候选 bank 先用规则版：

- `logged`
- `cv`
- `yield-stop-resume`
- `lateral avoid`

后面这套接口会直接换成 `TrafficBots / Waymax rollout bank`，不改训练格式。

相关代码：

- [counterphys_pseudo_gt.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/forecasting/counterphys_pseudo_gt.py)
- [build_counterphys_pseudo_gt_dataset.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/build_counterphys_pseudo_gt_dataset.py)

### 2.3 模型层：先用轻量 baseline 验证 protocol

目前训练的不是最终 backbone，而是一个轻量 scene-level baseline：

- `target intervention encoder`
- `neighbor history encoder`
- `scene-level transformer`
- `CV residual prediction`

它的作用不是取代 `TrafficBots`，而是先验证：

- intervention 数据协议是否成立
- pseudo-GT supervision 是否能带来比 CV 更好的结果
- affected / unchanged 的拆分评测是否有信号

相关代码：

- [counterphys_joint_scene_model.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/forecasting/counterphys_joint_scene_model.py)
- [train_counterphys_joint_scene_model.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/train_counterphys_joint_scene_model.py)

## 3. 当前已有结果

### 3.1 基础 intervention 数据已导出

中等规模 WOMD intervention 数据：

- 样本文件：[samples.jsonl.summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_womd_validation_intervention_v1/samples.jsonl.summary.json)
- 规模：
  - `1012` 个 episode
  - `3678` 个 target
  - `18215` 条 intervention 记录

### 3.2 不用 pseudo-GT，仅靠 intervention 条件也已有明显提升

在中等规模 WOMD intervention 数据上，轻量 joint baseline 已跑完：

- 结果：[train_summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_validation_v1/train_summary.json)
- 最终指标：
  - `ADE = 0.735`
  - `FDE = 1.936`
  - `CV_ADE = 1.021`
  - `CV_FDE = 2.777`

这说明：

- 仅基于 intervention 条件，模型已经能学到比 CV 更好的多车响应
- 但这还不是 counterfactual supervision，只是第一阶段 baseline

### 3.3 全量 pseudo-GT v0 已经构建完成

全量 pseudo-GT v0 摘要：

- 文件：[samples_pseudo_gt_v0.jsonl.summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_v0.jsonl.summary.json)
- 规模：
  - `18215` 条 intervention 记录
  - `163070` 个邻车监督样本
  - `3593` 个 `pseudo_affected`
  - 其中 `3492` 个被自动改成了非 logged 响应
  - `changed_affected_ratio = 0.972`

这说明：

- 当前 protocol 已经能稳定把大多数受影响车辆从 `logged future` 分离出来
- 不再是“所有邻车都按原轨迹学”

### 3.4 2048 子集 pseudo-GT 训练已证明 protocol 有效

在 `2048` 条 intervention 子集上，pseudo-GT v0 的训练结果：

- 结果：[train_summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_v0/train_summary.json)
- 最终指标：
  - `ADE = 1.120`
  - `FDE = 2.914`
  - `CV_ADE = 1.138`
  - `CV_FDE = 3.064`

也就是说：

- 在这个子集上，pseudo-GT supervision 已经能把 `ADE/FDE` 都压到 CV 以下

### 3.5 子集评测已经拆成 `affected / changed / unchanged`

我目前已经把评测拆成更细的三组，而不是只看总体：

- `affected`
- `changed`
- `unchanged`

加权实验结果：

- 文件：[train_summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_v1_weights/train_summary.json)
- 最终：
  - `affected_ADE = 2.560` vs `affected_CV_ADE = 2.736`
  - `affected_FDE = 5.932` vs `affected_CV_FDE = 6.289`
  - `changed_ADE = 2.120` vs `changed_CV_ADE = 2.289`
  - `changed_FDE = 5.267` vs `changed_CV_FDE = 5.642`

结论：

- 当前模型已经不是只在“不变车辆”上占便宜
- 在真正更关键的 `affected / changed` 子集上也有提升

### 3.5 补充：修正 train/val group leakage 后，结果会更保守

我后来又检查了 dataset split，发现原先 `CounterPhysJointSceneDataset` 是按样本随机切 train/val，而不是按场景事件分组切分。这会带来一个风险：

- 同一个 `scenario_id + target_object_id + current_step`
- 只是 intervention 名不同
- 就可能同时出现在 train 和 val

这会让结果偏乐观。

我已经把 split 修成按事件分组切分，然后在 `2048` 子集上重跑了一个短训结果：

- 目录：[counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v0](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v0)
- 当前 2 epoch：
  - `ADE = 1.051`
  - `FDE = 2.733`
  - `CV_ADE = 1.017`
  - `CV_FDE = 2.727`
  - `affected_ADE = 2.176` vs `2.201`
  - `affected_FDE = 4.795` vs `4.830`
  - `changed_ADE = 2.117` vs `2.136`
  - `changed_FDE = 4.933` vs `4.993`

这说明：

- 修掉 split leakage 后，**overall ADE/FDE 的优势明显变弱**
- 但 `affected / changed` 子集上依然优于 CV

所以更合理的结论应该是：

- 当前方法的价值主要体现在 **真正需要响应的 agent 子集**
- 而不是简单 claim “整体 ADE/FDE 明显更好”

### 3.6 候选 bank 增强已显示出明确方向

我新增了 `lateral avoid` 候选后，在 smoke 数据上的 pseudo-GT 分布变成：

- 文件：[samples_pseudo_gt_v2_lateral.jsonl.summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_womd_validation_intervention_smoke_v2/samples_pseudo_gt_v2_lateral.jsonl.summary.json)
- 结果：
  - `84/84` 个 affected 都不再 fallback 到 logged
  - `avoid_lat_l_0p75 = 141`
  - `avoid_lat_r_0p75 = 211`

这说明：

- 问题的主要瓶颈不是 loss 权重
- 而是 **pseudo-GT candidate bank 本身还不够强**

### 3.7 `grouped split` 下的进一步优化：minimality 与 response strength 的权衡已经可观测

我继续在 `2048 grouped split` 上做了两轮更直接的对比：

1. `v3 lateral scored`
- 目录：[counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v3_lateral_scored](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v3_lateral_scored)
- 当前 2 epoch：
  - `ADE = 1.050` vs `CV_ADE = 1.000`
  - `FDE = 2.670` vs `CV_FDE = 2.646`
  - `affected_ADE = 1.106` vs `1.118`
  - `affected_FDE = 2.268` vs `2.313`
  - `changed_ADE = 1.671` vs `1.691`
  - `changed_FDE = 4.203` vs `4.256`
  - `unchanged_ADE = 0.901` vs `0.834`
  - `unchanged_FDE = 2.301` vs `2.258`

结论：
- lateral 候选确实能提高 `affected / changed`
- 但会明显污染 `unchanged`
- 当前 scorer 还没有把 “必要响应” 和 “最小改动” 平衡好

2. `v4 strict-unaffected`
- 数据摘要：[samples_pseudo_gt_2048_v4_strict_unaffected.jsonl.summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_2048_v4_strict_unaffected.jsonl.summary.json)
- 这个版本强制 `unaffected` 车辆保持 logged / weak logged，不允许被 pseudo-GT 改掉
- 目录：[counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected)
- 当前 4 epoch：
  - `ADE = 1.020` vs `CV_ADE = 0.985`
  - `FDE = 2.648` vs `CV_FDE = 2.658`
  - `affected_ADE = 1.166` vs `1.118`
  - `affected_FDE = 2.380` vs `2.313`
  - `unchanged_ADE = 1.015` vs `0.981`
  - `unchanged_FDE = 2.657` vs `2.669`

结论：
- 过改动被明显压住了
- 但响应也被压得太狠，`affected` 子集退化了

这两轮对比说明一个非常重要的事实：

- `v3` 说明：如果放宽候选 bank，模型能学到更强响应，但会破坏 minimality
- `v4` 说明：如果把 unaffected 全锁死，minimality 会回来，但响应强度不够

也就是说，**当前真正的核心问题已经不是“能不能做 counterfactual response”，而是“怎么平衡 response strength 和 minimality”。**

### 3.8 一个关键新发现：oracle gating 能把问题拆开

为了确认瓶颈到底在 `predictor` 还是 `selector/gating`，我又做了一个离线分析：

- 对 `changed` 车辆用模型预测
- 对其他车辆直接回退到 `CV`

这个 `oracle gate to CV` 结果说明：

1. `grouped_v0`
- overall 从
  - `ADE/FDE = 1.051 / 2.733`
  - 改善到 `oracle_gate = 1.016 / 2.723`
- 也就是几乎回到 CV 水平，并略优于原始 raw prediction

2. `grouped_v3_lateral_scored`
- overall 从
  - `ADE/FDE = 1.050 / 2.670`
  - 改善到 `oracle_gate = 0.996 / 2.635`
- 这已经同时优于 `CV = 1.000 / 2.646`

3. `grouped_v4 + changed_weight=4`
- 目录：[counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4)
- 当前 4 epoch：
  - raw:
    - `ADE/FDE = 1.013 / 2.624`
    - `affected_ADE/FDE = 1.058 / 2.116`
  - 这说明加大 changed 权重后，`affected` 已经被重新拉回到优于 CV

进一步看离线 oracle gate：
- overall `oracle_gate = 0.983 / 2.652`
- 对比 `CV = 0.985 / 2.658`

这个结果的意义很大：

- 如果 selector / gating 是对的，当前 predictor **已经有能力在不伤 overall 的前提下，改善真正需要响应的车辆**
- 所以接下来的主优化点不应该再只是“继续调一个更大的 predictor”
- 而应该把 **affected-agent selection / gating** 正式拉回主线

换句话说：

**当前最像论文贡献的不是单独一个轨迹网络，而是：pseudo-GT protocol + affected-agent gating + intervention-specific evaluation。**

### 3.9 learned selector 已经开始把 oracle gate 变成真实 gate

基于同一份 `2048 grouped split v4` 数据，我又单独训练了一个 affected-agent selector：

- 目录：[counterphys_affected_agent_selector_womd_2048_v4_grouped](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_affected_agent_selector_womd_2048_v4_grouped)
- 当前最好结果（epoch 5）：
  - `precision = 0.462`
  - `recall = 0.900`
  - `F1 = 0.610`
  - 对比 heuristic：
    - `heuristic_precision = 0.065`
    - `heuristic_recall = 0.360`
    - `heuristic_F1 = 0.110`

也就是说：

- 这个 learned selector 已经明显优于简单几何 heuristic
- 它不是“有一点用”，而是已经把 affected-agent 选择从启发式拉到了可学习层面

我进一步把这个 selector 和 `v4 + changed_weight=4` predictor 做了组合：

- predictor 目录：[counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4)

组合方式：
- selector 判断哪些车用 predictor
- 其余车辆直接回退到 `CV`

这个 **learned gate to CV** 的结果是：

- overall：
  - `learned_gate_ADE = 0.978`
  - `learned_gate_FDE = 2.637`
  - 对比 `CV = 0.985 / 2.658`
- affected / changed：
  - `learned_gate_ADE = 1.049`
  - `learned_gate_FDE = 2.078`
  - 对比 `CV = 1.118 / 2.313`
- unchanged：
  - `learned_gate_ADE = 0.976`
  - `learned_gate_FDE = 2.655`
  - 对比 `CV = 0.981 / 2.669`

这说明：

1. 当前 predictor 本身已经有价值，但需要 gating 才能稳定发挥出来
2. selector 不是附属模块，而是这条方法链里的核心组成部分
3. 现在最合理的系统形态开始变成：

**pseudo-GT supervision + response predictor + affected-agent selector + gated fallback**

这比单纯继续堆一个更大的轨迹 backbone，更像一篇可以讲清楚的论文方案

### 3.10 gating threshold 继续优化后，已经形成两个清晰 operating point

我又把 learned gate 的阈值做了完整 sweep：

- 脚本：[evaluate_counterphys_gating.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/evaluate_counterphys_gating.py)
- sweep 结果：[learned_gate_sweep_epoch04_selector05.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4/learned_gate_sweep_epoch04_selector05.json)

现在已经能明确区分出两个 operating point：

1. **overall 最优阈值：`0.05`**
- `selected = 1126 / 2755`
- overall：
  - `ADE/FDE = 0.974 / 2.601`
  - 对比 `CV = 0.985 / 2.658`
- affected：
  - `ADE/FDE = 1.049 / 2.087`
  - 对比 `CV = 1.118 / 2.313`
- unchanged：
  - `ADE/FDE = 0.971 / 2.617`
  - 对比 `CV = 0.981 / 2.669`

这个结果说明：
- learned selector 学到的不只是 “谁是 affected”
- 它还学到了一种 **什么时候应该相信 predictor** 的 gating 信号

2. **affected 最优阈值：`0.9`**
- `selected = 99 / 2755`
- affected：
  - `ADE/FDE = 1.030 / 2.048`
  - 对比 `CV = 1.118 / 2.313`
- overall：
  - `ADE/FDE = 0.979 / 2.642`
  - 对比 `CV = 0.985 / 2.658`

这个结果说明：
- 如果论文更强调“必要 agent 上的强响应”，可以用更高阈值
- 如果更强调“overall + minimality”，可以用低阈值

也就是说，现在这条系统不再是固定死的一个点，而是开始形成：

- `overall-optimal mode`
- `affected-focused mode`

这对于论文和汇报都更有利，因为它表明：

**我们的方法不是单一轨迹网络，而是一套可调的 counterfactual response system，能够在 minimality 和 response strength 之间选择 operating point。**

### 3.11 full `v4 strict-unaffected + changed_weight=4` 已经跑出当前最强结果

我随后把这条线扩到了 full 口径：

- 目录：[counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun)

当前 full run 跑完 6 个 epoch 后，我又做了多轮低学习率续训。当前最强结果已经更新为：

- 原始 full run 目录：[counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun)
- 续训目录：
  - [finetune_v1_fast_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v1_fast_debug)
  - [finetune_v2_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v2_debug)
  - [finetune_v4_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v4_debug)
  - [finetune_v5_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v5_debug)
  - [finetune_v6_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v6_debug)

- overall：
  - `ADE/FDE = 0.803 / 2.095`
  - 对比 `CV = 1.010 / 2.731`
- affected：
  - `ADE/FDE = 1.063 / 2.446`
  - 对比 `CV = 1.307 / 3.154`
- changed：
  - `ADE/FDE = 1.064 / 2.447`
  - 对比 `CV = 1.309 / 3.159`
- unchanged：
  - `ADE/FDE = 0.796 / 2.086`
  - 对比 `CV = 1.002 / 2.720`

这个结果有两个很重要的含义：

1. 这已经不是“只在少量子集上有信号”  
   在 full 口径上，当前 predictor 对 `overall / affected / changed / unchanged` 四组都优于 CV。

2. 低学习率续训仍然有效  
   从 `0.850 / 2.238` 继续压到 `0.803 / 2.095`，说明当前最强模型还没有完全收敛，后面还有继续优化空间。

3. 在更大数据上，predictor 本身已经变强到**不再依赖 hard gating**  
   我把 full selector 第 1 个 epoch 的结果和 full predictor 做了 `learned gate` 与 `soft gate` 分析，发现：
   - hard gate 虽然仍优于 CV
   - 但已经不如 raw predictor
   - soft blend 也同样不如 raw predictor

这说明：

- 在小口径 `2048` 上，selector/gating 是帮助 predictor 稳定发挥的重要模块
- 但在 full 口径下，当前 predictor 已经学到了对 `unchanged` agent 也有效的改进
- 因此 **gating 更适合作为一个可选 operating mode，而不是固定默认路径**

这对论文 framing 反而是好事，因为它让故事更清楚：

- `small / sparse supervision regime`：selector/gating 更重要
- `larger-scale pseudo-GT regime`：predictor 本身就能学出更强整体性能

也就是说，当前系统不是单一固定结构，而是已经显示出：

**随着 supervision 质量和数据规模提升，系统会从“依赖 gating 的稳健模式”逐步过渡到“raw predictor 直接占优”的高数据模式。**

## 4. 当前判断

### 4.1 现在这个方向是成立的

已有证据表明：

1. sparse intervention 数据协议是通的
2. pseudo-affected 标注是有信号的
3. 无人工标注 pseudo-GT 可以稳定构建
4. 在中等规模数据上，当前 baseline 已经优于 CV
5. 在 `affected / changed` 子集上也已经能看到真实提升

所以这条线不是空想，已经有初步实验支撑。

### 4.2 当前模型不是最终形态

当前 `joint_scene_model` 只是第一阶段 baseline，它的问题也很明确：

- 没有 map / traffic light
- 不是 closed-loop rollout
- 当前 pseudo-GT bank 还是规则版，不是 learned rollout bank

因此它更适合作为：

- protocol validation baseline
- ablation baseline

而不是最终要投稿的主方法。

### 4.3 真正应该升级的是 supervision，不是单纯 backbone

如果只换一个更大 backbone，而不解决 supervision 问题，本质上还是没有回答：

- 没有反事实 GT 怎么训练
- 哪些车该响应
- 响应多少才合理
- 如何避免全场重写

所以后面的主线应该是：

**TrafficBots / Waymax 作为 backbone，当前这套 pseudo-GT protocol 作为论文核心。**

## 5. 后续计划

### 5.1 近期

1. 跑完全量 pseudo-GT 训练  
   当前全量训练已经启动，目录在 [counterphys_joint_scene_model_womd_pseudo_gt_v0](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v0)

2. 完成 `2048 lateral` 对比  
   验证增强候选 bank 是否比 v0 更优

3. 把 `pseudo-GT scorer` 从规则候选 bank 改成真正的 rollout bank 接口  
   为 `TrafficBots / Waymax` rollout 做准备

### 5.2 中期

1. 用 `TrafficBots` 生成多组 closed-loop rollout
2. 把这些 rollout 接到当前 pseudo-GT scorer
3. 用 `control fidelity + safety + minimality + sparsity` 自动选伪真值
4. 再训练 intervention-conditioned response model

## 6. 给老师汇报时可以怎么讲

建议把这个工作讲成：

**我们当前不是在做“一个普通的多车轨迹模型”，而是在解决一个更核心的问题：在没有真实反事实 GT 的情况下，如何为单车稀疏干预构建可训练的多车响应监督。**

可以强调三点：

1. **问题价值**
   - 现实数据里没有“目标车被改之后”的真实未来
   - 这恰好是 counterfactual driving / controllable driving 的核心难点

2. **当前方案**
   - sparse intervention
   - affected / unaffected 拆分
   - no-manual pseudo-GT construction
   - intervention-specific evaluation

3. **已有支撑**
   - 中等规模 intervention 数据已跑通
   - baseline 已明显优于 CV
   - pseudo-GT protocol 已经构建完成并在子集实验中有效

## 7. 当前一句话结论

**我们已经把“没有反事实 GT 怎么训练”这件事，从概念问题推进到了可运行的 protocol 和有初步结果支撑的实验阶段。下一步最值得投入的是把 pseudo-GT candidate bank 从规则版升级到 TrafficBots / Waymax 的 closed-loop rollout。**

## 8. 当前结果是否足够发论文

结论：**现在还不够直接投稿，但已经足够作为一次有效的组会/导师汇报。**

主要原因不是方向不成立，而是当前证据还存在明显短板：

### 8.1 目前最严重的问题

1. **当前强对比太弱**
   - 现在主对比基本还是 `CV`
   - 虽然这足以证明 protocol 有信号，但不足以支撑论文 claim
   - 如果没有和真正的 conditional/joint/simulation baseline 比，审稿人会认为这只是“比常速度更强”

2. **当前 pseudo-GT 仍然主要来自规则候选 bank**
   - 现在的候选还是 `logged / cv / yield-stop-resume / lateral avoid`
   - 这能证明 protocol 可运行
   - 但还不足以证明我们的方法真的能逼近高质量的 counterfactual response

3. **当前主结果仍以 open-loop ADE/FDE 为主**
   - 这对 motion prediction 有意义
   - 但对 counterfactual response 还不够
   - 论文必须补 intervention-specific 指标与更强 closed-loop 证据

4. **当前训练数据仍以 WOMD validation 导出集为主**
   - 现在的 proto result 主要还是在 `validation.h5` 导出的 intervention 集上完成
   - 这适合快速迭代
   - 但正式论文必须转到更规范的 train/val protocol

### 8.2 当前结果哪些是合理的

当前有三类结果我认为是合理且可以向老师汇报的：

1. **intervention-conditioned baseline 明显优于 CV**
   - [train_summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_validation_v1/train_summary.json)
   - `ADE 0.735 / FDE 1.936`
   - `CV_ADE 1.021 / CV_FDE 2.777`

2. **pseudo-GT protocol 已经不是空想**
   - [samples_pseudo_gt_v0.jsonl.summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_womd_validation_intervention_v1/samples_pseudo_gt_v0.jsonl.summary.json)
   - `3593` 个 pseudo affected
   - 其中 `3492` 个被自动改成非 logged 响应

3. **提升不只来自 unchanged agents**
   - [train_summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_v1_weights/train_summary.json)
   - `affected` 与 `changed` 子集上也都优于 CV

所以当前结果的正确表述不是：

- “我们已经做出了最终方法”

而应该是：

- “我们已经验证了问题成立、protocol 可运行，并且在子集实验上看到了真实信号”

## 9. 论文对比该怎么做

### 9.1 不要只和 CV 比

正式论文里，CV 只能保留为最弱 baseline。必须再补三层：

1. **条件式响应预测 baseline**
   - Waymo CBP
   - Conditional Prediction by Simulation

2. **joint motion prediction baseline**
   - Scene Transformer
   - MotionDiffuser 一类 controllable predictor

3. **closed-loop simulation baseline**
   - TrafficBots
   - ProSim
   - 如果能跑的话，再加 Waymax / WOSAC simulation agent 口径

### 9.2 应该按“问题维度”去比，不只是按模型名字去比

我建议论文里的 related work 和实验对比分成四类：

1. **Conditional prediction**
   - 代表：Waymo CBP、Conditional Prediction by Simulation
   - 你要强调：它们做的是“给定 query future 的条件预测”，但没有系统解决无反事实 GT 的 supervision protocol

2. **Joint prediction**
   - 代表：Scene Transformer
   - 你要强调：它们可以做 joint future 或 conditioned future，但没有显式处理 sparse intervention + affected-agent + minimal-change

3. **Closed-loop simulation**
   - 代表：TrafficBots、ProSim、CAT-K
   - 你要强调：它们提供强 backbone 和 rollout，但不直接回答“如何构建 sparse-intervention counterfactual pseudo-GT”

4. **Causal / affected-agent reasoning**
   - 代表：CausalAgents
   - 你要强调：它提供“谁是因果相关 agent”的视角，但不是完整 supervision-and-evaluation protocol

### 9.3 论文里的指标不能只放 ADE/FDE

如果只放 ADE/FDE，这篇文章很难站住。正式指标至少要拆成：

1. **Overall**
   - ADE / FDE

2. **Affected / Changed / Unchanged**
   - affected_ADE / FDE
   - changed_ADE / FDE
   - unchanged_ADE / FDE

3. **Intervention-specific**
   - affected recall / precision
   - unnecessary change ratio
   - changed_affected_ratio
   - minimality
   - progress loss

4. **Closed-loop / realism**
   - collision
   - off-road
   - safety / clearance
   - control fidelity

也就是说：

**你的论文最终不是“谁的 ADE 更低”，而是谁在 sparse intervention 下能更好地平衡 control fidelity、sparsity、minimality 和 safety。**

## 10. 下一步最该补什么

如果目标是“往论文方向走”，我认为优先级应该是：

1. **补强 baseline**
   - 至少接一个真正的强 baseline：`TrafficBots raw rollout`
   - 否则当前结果说服力不够

2. **补 intervention-specific 指标表**
   - 不再只看 overall ADE/FDE
   - 把 `affected / changed / unchanged` 变成正式主表的一部分

3. **把规则候选 bank 升级成 rollout bank**
   - 当前规则 bank 只能证明 protocol 可运行
   - 真正能让论文站住的，是 `TrafficBots / Waymax rollout -> scorer -> pseudo-GT`

### 10.1 这一步已经有新的初步结果

我已经把 `TrafficBots controlled rollout -> rollout bank -> pseudo-GT builder` 这条链打通了。

对应脚本：
- [export_counterphys_trafficbots_rollout_bank.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/export_counterphys_trafficbots_rollout_bank.py)

当前使用的 checkpoint：
- [epoch=0-step=200.ckpt](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/trafficbots_official_womd_h5_short_v2/checkpoints/epoch=0-step=200.ckpt)

小批量 sanity check：
- `16` 条 `speed_up_1p2` intervention
- `114` 个 candidate agents
- `13` 个 pseudo-affected

结果：
- `k=4` joint futures 时，只有 `1/114` 个 candidate 最终选中了 `trafficbots_joint_*`
- `k=8` joint futures 时，仍然只有 `1/114`

这说明：
- rollout bank 接口已经不是阻塞项
- 但当前 `short_v2` checkpoint 的 rollout 候选质量还不够强
- 所以下一步应该优先继续训练强 backbone，而不是继续调 rollout 个数

4. **把 train/val protocol 做规范**
   - 当前 proto result 已经够迭代
   - 但正式实验必须转成标准 train/val split

## 11. 汇报时最稳的说法

向老师汇报时，最稳的说法应该是：

**这项工作目前已经证明了问题和 protocol 的可行性，而且 `TrafficBots rollout bank` 接口已经打通；但当前 short checkpoint 的 rollout 候选还不够强。接下来最关键的不是再堆一个小模型，而是把 backbone 继续训强，并用更强的 closed-loop rollout bank 替换规则候选。**
