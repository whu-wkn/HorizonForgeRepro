# CounterPhys 主会论文可执行方案

## 0. 结论先行

如果要冲主会，论文主问题不能再写成：

- 多智能体轨迹预测
- 受控车辆插入后其他车怎么响应
- 把预测接回视频编辑

这些问题单独拿出来都已经被做过很多。

真正还能成立、并且和当前仓库资产强相关的问题应该写成：

**在真实驾驶场景中，给定对单个受控车辆的稀疏反事实干预，如何让其他交通参与体产生因果一致、最小必要、闭环稳定的联合响应，并将该反事实世界落回真实场景编辑。**

一句话概括：

**不是预测未来，而是学习“稀疏干预下的反事实多车响应”。**

这才是主会级别的问题。

## 1. 文献调研后的判断

### 1.1 已经被做过的部分

下面这些方向本身都不是空白：

- `ego future -> others response`
  - Waymo `Conditional Behavior Prediction`
- `joint conditioned prediction`
  - `Scene Transformer`
- `controllable multi-agent forecasting`
  - `MotionDiffuser`
- `interactive closed-loop sim agents`
  - `InterSim`
  - `TrafficBots V1.5`
  - `SMART`
  - `CAT-K`
- `promptable / controllable traffic simulation`
  - `ProSim`
  - `CtRL-Sim`
- `controllable driving scene editing`
  - `DriveEditor`
  - `HorizonForge`
- `photorealistic closed-loop simulator`
  - `HUGSIM`

因此，下面这些说法都不够新：

- 我们预测目标车干预后的其他车轨迹
- 我们做一个更可控的 driving editor
- 我们把 sim agent 接回视频
- 我们训练一个多智能体 world model

### 1.2 真正还没被解决好的点

现有工作里，最明显还没被同时解决的，是这四件事的交集：

1. `sparse intervention`
   - 给的不是完整 future，而是稀疏锚点/局部编辑意图

2. `causal response attribution`
   - 不是所有车都应该变，要先判断谁应该响应

3. `minimal necessary response`
   - 响应不能过猛，不能“全场重写”

4. `grounding to captured scene editing`
   - 不是纯 vector-domain 仿真，而是要最终落回真实场景编辑/视频

### 1.3 最终论文问题

因此，主问题应定义为：

**Sparse-Intervention Counterfactual Response in Editable Driving Scenes**

更具体一点：

给定一个真实驾驶场景历史 `H`、地图 `M`、以及对单个目标车辆的稀疏干预 `u`，
系统需要生成其他交通参与体的联合反事实响应 `Y_cf`，满足：

- 目标车辆严格遵守干预
- 只有因果相关的 agent 明显响应
- 无关 agent 尽量保持原始未来不变
- 响应在闭环 rollout 中仍然稳定、自然、无碰撞
- 该反事实结果能够驱动真实场景编辑和渲染

这和已有工作的区别是：

- 不是 open-loop 预测
- 不是 generic prompt simulation
- 不是 full-trajectory control
- 不是纯视频编辑

## 2. 论文核心主张

建议整篇论文的主张写成：

> 现有多智能体预测、仿真和驾驶视频编辑方法，尚未系统解决“稀疏反事实干预下的因果一致多车响应”问题。我们提出一个新的任务、一个新的训练协议和一个新的闭环响应模型，使系统在仅给定受控单车稀疏控制的情况下，能够只改变真正需要改变的交通参与体，并生成最小必要、物理合理、可渲染的联合反事实未来。

论文核心创新应包含三部分：

1. 新任务与 benchmark
2. 新模型或新训练协议
3. 新评测指标

## 3. 推荐方法路线

## 3.1 方法名建议

先起一个工作名，避免讨论时一直说“那个 counterfactual thing”：

- `CIRRUS`
  - `Causal Intervention Response for Realistic Urban Scenes`
- 或更直接一点：
  - `CounterPhys-CIR`
  - `CounterPhys-SICR`

本文以下用 `CounterPhys-CIR` 表示。

## 3.2 方法整体结构

方法由五个模块组成：

1. `Sparse Intervention Encoder`
2. `Dense Target Plan Constructor`
3. `Causal Response Selector`
4. `Closed-loop Counterfactual World Model`
5. `Render-grounded Evaluation Layer`

### 3.2.1 Sparse Intervention Encoder

输入不是完整 target future，而是稀疏控制：

- 4 到 8 个 anchor points
- maneuver token
  - keep-lane
  - slow-down
  - speed-up
  - early-turn
  - late-turn
  - lane-change-left/right
- 初始插入状态

目标是统一形成一个 `target intervention token sequence`。

### 3.2.2 Dense Target Plan Constructor

因为 world model 更适合接收 dense state rollout，
所以需要先把稀疏干预转成 dense target future。

推荐做法：

- map-aware spline / clothoid densification
- lane projection
- speed profile smoothing
- yaw and curvature completion

输出是：

- `x, y, yaw, speed` over horizon

注意：
这一步不是论文主创新，但它必须稳定。

### 3.2.3 Causal Response Selector

这是论文里第一个真正有新意的模块。

它要回答：

**哪些 agent 应该因为这次干预而改变未来？**

而不是默认所有 agent 都改。

建议输出：

- `affected_mask`
- `affected_score`
- `interaction_type`
  - yield
  - keep
  - merge
  - brake
  - overtake

这个模块的作用是：

- 限制修改范围
- 提高反事实解释性
- 给 minimal-change 约束提供作用域

### 3.2.4 Closed-loop Counterfactual World Model

这是主模型主体。

推荐从现有可落地主干开始，而不是从零写全新 simulator：

- 第一阶段主干：`TrafficBots V1.5`
- 第二阶段升级主干：`SMART/CAT-K`

在主干之上增加：

- `controlled-agent override`
- `intervention-conditioned latent`
- `affected-agent gating`
- `minimal-change regularization`

rollout 时：

- 目标车状态被外部 target plan 固定
- 其他 agent 由模型闭环生成
- 未受影响 agent 被鼓励接近原始未来
- 受影响 agent 允许偏离原始未来，但要满足 realism 和 safety

### 3.2.5 Render-grounded Evaluation Layer

最终不是只在 WOMD vector-domain 评估。

还要把反事实 rollout 接回：

- OmniRe / HorizonForge / scene23 渲染底座

这一步不是主训练环节，而是论文的重要验证：

- 证明方法不是只在 BEV 看起来合理
- 而是能驱动真实驾驶场景编辑

## 4. 数据与 benchmark 方案

## 4.1 训练数据

主训练数据用：

- `WOMD v1.2.0 scenario`
- `WOSAC / Waymax` 作为 closed-loop 评测工具

辅助标签用：

- `CausalAgents`

理由：

- WOMD/WOSAC 是当前主流 sim-agent 训练与评测底座
- CausalAgents 提供了“哪些 agent 真正有因果影响”的额外监督信号

## 4.2 关键困难

真实日志里没有“干预后世界”的 ground truth。

这意味着你不能像普通 supervised learning 那样，
拿 intervention 后的真响应去监督。

所以这篇论文的关键，不是“收更多标注”，而是：

**如何在 observational logs 上构造可训练的 counterfactual protocol。**

## 4.3 可执行的数据构造

建议训练数据按下面方法自动构造。

### 4.3.1 选择候选场景

优先选：

- 交互密集场景
- intersection / merge / cut-in
- 目标车周围存在 1 到 5 个潜在响应 agent

场景筛选规则：

- 车辆类 target only
- 至少一个邻车与 target 在未来 `T` 秒内最小距离小于阈值
- 或 CausalAgents 标注中 scene 交互性较高

### 4.3.2 选择 controlled agent

每个 scene 中随机采样 1 辆 target 车，但偏向：

- intersection-turning
- merge
- lane change
- deceleration interaction

### 4.3.3 生成 sparse interventions

对 target 车生成 4 类稀疏干预：

1. `subsampled-gt`
   - 从原始 GT future 取稀疏点
   - 这是 identity / warm-up 样本

2. `timing perturbation`
   - 更早转弯 / 更晚转弯
   - 更早减速 / 更晚减速

3. `speed perturbation`
   - 同路径但速度缩放

4. `lateral perturbation`
   - lane-keeping 内的偏移
   - 或换道目标

注意：
第一版不要直接把“任意插入新车”作为主训练协议。
那是视频 benchmark 的展示项，不是训练主线。

### 4.3.4 densify 为 dense target future

把 sparse intervention 变成 dense future：

- map-constrained spline
- heading completion
- speed/yaw-rate smoothing

### 4.3.5 构造 pseudo affected set

因为没有真实“谁会响应”的标注，
第一版用 pseudo labels：

- 与 dense target future 时空接近
- TTC 小于阈值
- 将共享 lane / merge conflict zone / intersection conflict zone
- CausalAgents scene prior

这给 `Causal Response Selector` 提供可训练标签。

## 4.4 评测 benchmark

论文里建议分两个 benchmark：

### A. Vector-domain benchmark

基于 WOMD/Waymax：

- 大规模训练和定量评测

### B. Video-grounded benchmark

基于 `scene23` 和少量高质量编辑场景：

- 小规模但高质量
- 用于展示可视化、human study 和 edit realism

这样论文就有：

- 大规模定量证据
- 高说服力可视化证据

## 5. 模型设计

## 5.1 基线选择

建议不要一开始就造一个全新 backbone。

推荐策略：

- `Backbone v1`: `TrafficBots V1.5`
- `Backbone v2`: `SMART + CAT-K`

原因：

- 你现在已经开始跑 `TrafficBots`
- 它更容易快速建立可运行实验闭环
- 之后如果结果成熟，再把方法模块迁移到 `SMART/CAT-K`

## 5.2 新增模块

### 5.2.1 Intervention Encoder

输入：

- target id
- sparse anchors
- maneuver token
- target validity mask

输出：

- intervention embedding

### 5.2.2 Affected-Agent Selector

输入：

- scene history
- dense target future
- map conflict features

输出：

- `p_affected(agent_j | intervention, scene)`

### 5.2.3 Minimal-Change Gated Rollout

rollout 时对不同 agent 施加不同正则：

- affected agents:
  - 可偏离原始 log future
  - 但需满足 realism / safety / route constraints

- unaffected agents:
  - 强约束接近原始 log future

这一步是论文最核心的行为归纳偏置。

### 5.2.4 Counterfactual Rollout Selection

推荐借鉴 `CAT-K` 的 closed-loop fine-tuning 思路，
但把排序目标改成 intervention-aware。

对每个 intervention 采样 `K` 个 closed-loop rollouts，
评分函数：

- `target_fidelity`
- `collision penalty`
- `offroad penalty`
- `wrong-way penalty`
- `kinematic infeasibility`
- `minimal-change penalty on unaffected agents`
- `response sufficiency reward on affected agents`

选择最优 rollout 作为训练目标。

这是最可执行、也最像论文创新的训练协议。

## 6. 训练方案

推荐四阶段训练。

## 6.1 Stage A: Base pretraining

目标：

- 在原始 WOMD/WOSAC 上获得稳定 closed-loop sim backbone

方法：

- 官方 `TrafficBots` 训练链
- 或 `SMART/CAT-K` 官方训练链

产物：

- 一个稳定 baseline

## 6.2 Stage B: Identity intervention warm-up

目标：

- 先让模型学会“给稀疏 control 但不破坏原场景”

做法：

- intervention 由 GT future 稀疏化得到
- dense target future 接近原始 GT
- 这一步重点学条件编码和 controlled-agent override

## 6.3 Stage C: Counterfactual intervention fine-tuning

目标：

- 学会真正的响应，而不是 replay

做法：

- 加入 speed/timing/lateral perturbation
- 训练 affected-agent selector
- 加 minimal-change gating
- 做 intervention-aware rollout selection

## 6.4 Stage D: Video-grounded adaptation

目标：

- 把 vector-domain 结果稳定接回渲染链

做法：

- 不需要在视频上重训主模型
- 只需要完成 scene adapter 和 benchmark integration

## 7. 损失函数设计

总损失建议如下：

`L = L_base + lambda1 * L_target + lambda2 * L_selector + lambda3 * L_unaffected + lambda4 * L_social + lambda5 * L_closed_loop`

### 7.1 `L_base`

原始 backbone 的行为克隆 / rollout loss

### 7.2 `L_target`

目标车控制一致性：

- dense future tracking
- sparse anchor consistency
- maneuver consistency

### 7.3 `L_selector`

affected-agent selector 的 BCE / focal loss

### 7.4 `L_unaffected`

对未受影响 agent 的最小变化约束：

- 与原始 logged future 的 L1/L2/NLL

### 7.5 `L_social`

社会与物理合理性：

- collision
- overlap
- offroad
- wrong-way
- jerk / yaw-rate smoothness

### 7.6 `L_closed_loop`

基于 rollout selection 的 fine-tuning loss

## 8. 评测方案

## 8.1 不能只看 ADE/FDE

如果只报 ADE/FDE，这篇论文会很弱。

必须同时报：

- control fidelity
- causality / attribution
- minimality
- closed-loop realism
- video edit quality

## 8.2 向量域指标

### A. Controlled-agent fidelity

- sparse anchor error
- target future ADE/FDE
- maneuver success rate

### B. Closed-loop realism

基于 Waymax/WOSAC：

- overlap
- offroad
- wrong-way
- route-following
- kinematic infeasibility
- log divergence

### C. Counterfactual minimality

这是本文必须新加的：

- unaffected agent displacement from log future
- scene-level total deviation
- progress loss on unaffected agents

### D. Response sufficiency

- collision avoidance success
- min clearance gain for affected agents
- affected agent progress loss

### E. Affected-agent detection

- precision / recall / F1

## 8.3 视频域指标

- edit success rate
- temporal consistency
- human preference
- response plausibility user study

## 9. 对比基线

论文里至少要有 4 组基线。

### 9.1 预测类

- Scene Transformer
- MotionDiffuser

### 9.2 交互仿真类

- InterSim
- TrafficBots V1.5
- SMART
- CAT-K
- ProSim
- CtRL-Sim

### 9.3 编辑类

- DriveEditor
- HorizonForge

### 9.4 简单控制类

- replay
- constant velocity
- rule-based response

## 10. 真正的论文贡献应该怎么写

建议写成这三条：

1. 我们定义了 `sparse-intervention counterfactual response` 任务与 benchmark。
2. 我们提出一种因果一致、最小变化的闭环响应训练协议。
3. 我们证明该响应模型不仅提升 vector-domain realism，也能驱动真实驾驶场景编辑。

不要把贡献写成：

- 我们接了一个更强 backbone
- 我们做了更好渲染
- 我们做了更多 demo

这些都不够主会。

## 11. 在当前 repo 里的落地路径

下面是最实际的实现路线。

## 11.1 第一批必须新增的文件

- `src/horizonforge_repro/run/export_counterphys_intervention_dataset.py`
- `src/horizonforge_repro/forecasting/counterphys_intervention_encoder.py`
- `src/horizonforge_repro/forecasting/counterphys_affected_agent_selector.py`
- `src/horizonforge_repro/forecasting/counterphys_counterfactual_rollout.py`
- `src/horizonforge_repro/run/train_counterphys_counterfactual_response.py`
- `src/horizonforge_repro/run/eval_counterphys_counterfactual_response.py`
- `src/horizonforge_repro/run/render_counterphys_counterfactual_benchmark.py`

## 11.2 复用的现有资产

- `third_party/TrafficBotsV1.5`
- 现有 `scene23` benchmark 与 render pipeline
- 现有 `forecast.json -> render` 闭环
- 现有 interaction summary 可视化

## 11.3 最小可行实现顺序

### Milestone 1

- 跑通官方 `TrafficBots` on WOMD
- 得到稳定 baseline

### Milestone 2

- 导出 intervention dataset
- 只做 identity intervention

### Milestone 3

- 加 target override
- 加 sparse control encoder

### Milestone 4

- 加 affected selector
- 加 minimal-change loss

### Milestone 5

- 加 intervention-aware rollout selection

### Milestone 6

- 跑 vector benchmark
- 接回 scene23 video benchmark

## 12. 风险与对策

## 12.1 风险一：没有 counterfactual GT

对策：

- 用 pseudo affected labels
- 用 minimality + closed-loop selection 替代直接监督

## 12.2 风险二：模型过度保守

对策：

- separate affected/unaffected losses
- 不要全场都加重 replay regularization

## 12.3 风险三：模型全场重写

对策：

- 引入 scene-level minimality metric
- selector gating
- progress-preserving constraint

## 12.4 风险四：视频部分喧宾夺主

对策：

- 训练和主实验全放在 vector-domain
- 视频只做强验证，不做主训练任务

## 13. 最后建议

如果目标是主会，正确打法不是：

- 先做一个看起来很酷的视频系统
- 再给它找一个论文故事

而是：

- 先锁定这个真正有价值的问题：
  - `稀疏干预下的因果一致多车响应`
- 再围绕它设计数据、模型、训练和指标
- 最后把视频编辑作为强应用验证

一句话总结：

**把 CounterPhys 从“多模块系统”收缩成一个非常明确的科学问题：谁该响应，响应多少才合理，以及如何在没有 counterfactual ground truth 的情况下学出来。**

这才是最有机会变成主会论文的方向。

## 14. 关键参考

- Waymo `Conditional Behavior Prediction`
- `Scene Transformer`
- `MotionDiffuser`
- `InterSim`
- `TrafficBots V1.5`
- `SMART`
- `CAT-K`
- `ProSim`
- `CtRL-Sim`
- `CausalAgents`
- `DriveEditor`
- `HorizonForge`
- `HUGSIM`
- `Waymax`
