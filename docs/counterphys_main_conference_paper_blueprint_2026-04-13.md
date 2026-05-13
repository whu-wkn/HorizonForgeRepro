# CounterPhys 主会论文蓝图

## 1. 论文定位

这篇论文不应定位为：

- 一篇普通多智能体轨迹预测论文
- 一篇普通交通仿真论文
- 一篇普通驾驶视频编辑论文

它应定位为：

**一篇关于“稀疏单车干预引发的因果一致多车反事实响应”的方法论文，并以真实驾驶场景编辑作为强应用验证。**

这句话很重要。

它决定了：

- 训练主线在 vector-domain
- 论文主贡献在 response modeling
- 视频编辑是强应用验证，而不是训练主任务

## 2. 论文问题定义

## 2.1 正式问题

给定：

- 一个真实驾驶场景历史 `H`
- 地图和交通灯等场景上下文 `M`
- 一个目标车辆 `a*`
- 对该目标车辆的稀疏反事实干预 `u`

系统需要生成一个反事实未来 `Y_cf`，满足：

1. 目标车辆严格遵守稀疏干预；
2. 只有因果相关的交通参与体发生显著响应；
3. 不相关参与体尽量保持原始未来不变；
4. 联合 rollout 在闭环下仍然安全、自然、稳定；
5. 该反事实结果能驱动真实场景编辑与渲染。

## 2.2 稀疏干预的定义

本文中的稀疏干预不是完整 future trajectory。

它只包含：

- 少量 anchor points
- maneuver token
- speed/timing perturbation
- 可选 lane-change / turn bias

因此该问题不同于现有工作中常见的：

- full future conditioning
- dense prompt trajectory
- replay-style scene simulation

## 2.3 本文真正回答的问题

我们不是在问：

- “其他车会不会改变？”

而是在问：

- “谁应该改变？”
- “改变多少才合理？”
- “如何在没有 counterfactual ground truth 的条件下学出来？”

这三问合起来，才是本文的真实核心。

## 3. 题目候选

建议题目只在下面三类里选，不要发散。

### 题目候选 A

`CounterPhys: Sparse-Intervention Counterfactual Response for Editable Driving Scenes`

优点：

- 最稳
- 清楚
- 问题导向明确

### 题目候选 B

`Learning Causally Minimal Counterfactual Response for Editable Driving Scenes`

优点：

- 更强调“最小必要变化”
- 更像方法论文

风险：

- “causally minimal” 要靠实验撑住

### 题目候选 C

`Controlled-Agent Counterfactual World Models for Driving Scene Editing`

优点：

- 听起来更强

风险：

- 容易被拿去和更广义的 world model 论文正面对线

推荐：

- 初稿先用 A
- 如果结果很强，再升级到 B

## 4. 三条核心贡献

整篇论文的贡献必须只写三条，而且要能彼此区分。

### 贡献 1：新任务

我们提出 `sparse-intervention counterfactual response` 任务，
研究在仅给定目标车辆稀疏反事实干预的条件下，
如何生成其他交通参与体的联合闭环响应，
并将结果落回真实驾驶场景编辑。

### 贡献 2：新方法

我们提出一个由 `causal affected-agent selection` 和
`minimal-change closed-loop rollout` 组成的反事实响应框架，
使系统能够只改变真正需要响应的 agent，
并避免现有方法中常见的“全场重写”与“过度保守”。

### 贡献 3：新评测

我们建立统一评测协议，同时衡量：

- target control fidelity
- affected-agent accuracy
- minimality of response
- closed-loop realism
- video-grounded edit plausibility

## 5. 方法蓝图

方法建议叫：

`CounterPhys-CIR`

即：

`Counterfactual Intervention Response`

## 5.1 模块总览

方法由四个模块构成：

1. `Sparse Intervention Encoder`
2. `Dense Target Plan Constructor`
3. `Causal Affected-Agent Selector`
4. `Minimal-Change Closed-Loop Response Model`

## 5.2 Sparse Intervention Encoder

输入：

- target id
- sparse anchors
- maneuver token
- speed/timing intent

输出：

- intervention embedding

作用：

- 把 heterogeneous control 统一表示化
- 支持不同类型的 target edits

## 5.3 Dense Target Plan Constructor

把 sparse control densify 成 dense target plan：

- map-aware interpolation
- heading completion
- speed smoothing
- curvature regularization

输出状态：

- `x, y, yaw, speed`

注意：

这不是主要创新，但它必须稳定。

## 5.4 Causal Affected-Agent Selector

输入：

- scene history
- dense target plan
- spatial conflict features
- map conflict zone features

输出：

- affected probability for each agent
- optional interaction label

该模块回答：

**谁该因为这次干预而响应。**

这是整篇论文的第一个关键新意。

## 5.5 Minimal-Change Closed-Loop Response Model

以强 sim-agent backbone 为主体：

- 第一版：TrafficBots V1.5
- 第二版：SMART / CAT-K

关键改动：

- 目标车在 rollout 中被 external target plan override
- affected agents 使用自由响应 rollout
- unaffected agents 受到 minimal-change regularization

这样可以把整个场景分成两类 agent：

- 应该响应的
- 不该乱动的

这是本文的第二个关键新意。

## 5.6 Training without Counterfactual GT

这篇论文最难的点不是模型结构，而是：

**真实数据里没有 intervention 后的反事实世界。**

因此训练不能依赖直接监督，而应采用：

- pseudo affected labels
- identity intervention warm-up
- intervention-aware rollout selection
- closed-loop fine-tuning

这是本文的第三个关键新意。

## 6. 训练协议

## 6.1 Stage A: Backbone pretraining

在原始 WOMD/WOSAC 上获得稳定 closed-loop baseline。

## 6.2 Stage B: Identity intervention

从原始 GT future 稀疏采样 anchors，
让模型先学会“在不破坏原场景的情况下理解 intervention 输入”。

## 6.3 Stage C: Sparse counterfactual perturbation

对 target 车施加：

- speed perturbation
- timing perturbation
- lateral perturbation
- lane-change bias

并训练：

- affected selector
- minimal-change rollout

## 6.4 Stage D: Closed-loop intervention-aware fine-tuning

对每个 intervention 采样多组 rollout，
通过 intervention-aware scoring 选择更优响应进行 fine-tuning。

## 7. 关键损失

建议损失写成：

`L = L_control + L_affect + L_unaff + L_social + L_rollout`

### `L_control`

目标车对 sparse intervention 的一致性。

### `L_affect`

affected-agent selector 的监督损失。

### `L_unaff`

未受影响 agent 相对原始 future 的最小变化约束。

### `L_social`

collision / off-road / jerk / wrong-way 等社会与物理约束。

### `L_rollout`

closed-loop rollout ranking / selection loss。

## 8. 实验设计

## 8.1 数据集

### 大规模训练/评测

- WOMD v1.2.0
- Waymax / WOSAC
- optional CausalAgents labels

### 小规模视频 benchmark

- scene23
- 少量高质量真实编辑场景

## 8.2 对比基线

必须有下面四类。

### 预测类

- Conditional Behavior Prediction
- Scene Transformer
- MotionDiffuser

### 闭环仿真类

- InterSim
- TrafficBots V1.5
- SMART
- CAT-K
- ProSim

### 简单控制类

- replay
- constant velocity
- rule-based response

### 编辑系统类

- HorizonForge / DriveEditor 的非闭环版本

## 8.3 核心指标

### A. Control Fidelity

- target anchor error
- target dense future error
- maneuver success rate

### B. Causal Attribution

- affected-agent precision / recall / F1

### C. Minimality

- unaffected-agent displacement
- total scene deviation
- progress drop on unaffected agents

### D. Closed-loop Realism

- collision
- offroad
- wrong-way
- route consistency
- kinematic feasibility

### E. Video-grounded Plausibility

- edit success
- human preference
- response plausibility

## 8.4 关键消融

这篇论文的消融必须很强，否则方法贡献不成立。

必须做：

- no selector
- no minimal-change loss
- no rollout selection
- full-future control instead of sparse control
- vector-only vs with video-grounded evaluation

## 9. 最小可投稿版本

### 必须完成

- TrafficBots backbone on WOMD
- intervention dataset exporter
- selector + minimal-change losses
- vector-domain closed-loop benchmark
- scene23 video-grounded qualitative benchmark

### 可以先不做

- language instruction control
- arbitrary inserted new car generation
- end-to-end video training
- extremely large-scale user study

## 10. 摘要骨架

下面是一版可以直接扩写的摘要骨架。

### 摘要骨架

现有多智能体预测、交通仿真和驾驶视频编辑方法，通常假设较强的未来控制条件，或缺乏对受控单车干预所引发多车反事实响应的系统建模。我们研究一个新的问题：在仅给定目标车辆稀疏反事实干预的条件下，如何生成其他交通参与体因果一致、最小必要且闭环稳定的联合响应，并将该反事实结果落回真实驾驶场景编辑。为此，我们提出 CounterPhys-CIR，一个由稀疏干预编码、受影响 agent 选择和最小变化闭环 rollout 组成的统一框架。针对真实日志中不存在 counterfactual ground truth 的困难，我们进一步提出一种基于伪因果标签、身份干预预热和 intervention-aware rollout selection 的训练协议。我们在 WOMD/Waymax 上建立向量域 benchmark，并在真实可编辑驾驶场景上验证视频层面的反事实编辑效果。实验表明，我们的方法在 control fidelity、affected-agent attribution、minimality 和 closed-loop realism 上均优于强基线，并能生成更可信的反事实驾驶场景编辑结果。

## 11. 引言开头骨架

下面是一版引言 opening 的逻辑。

### 段落 1

Driving scene editing is becoming increasingly important for simulation, data augmentation, and interactive content creation. Recent methods can insert, remove, or modify vehicles in captured driving scenes with impressive visual quality.

### 段落 2

However, most existing systems assume that the edited vehicle trajectories are fully specified, or they treat the future of surrounding agents as independent prediction targets. In practice, users often provide only sparse edit intentions, and modifying one agent should induce coordinated responses from only a small subset of relevant traffic participants.

### 段落 3

This raises a new problem: sparse-intervention counterfactual response. Given a sparse intervention applied to one controlled vehicle, the system should determine which surrounding agents ought to react, how much they should react, and how to maintain a closed-loop, physically plausible future without unnecessarily rewriting the rest of the scene.

### 段落 4

This problem is not addressed by existing conditional motion prediction, closed-loop traffic simulation, or driving video editing methods alone. Conditional predictors do not explicitly enforce causal sparsity or minimality. Simulation models do not target sparse controlled edits in captured scenes. Editing methods do not model multi-agent counterfactual response in a closed loop.

### 段落 5

To address this gap, we propose ...

## 12. 论文结构建议

1. Introduction
2. Related Work
3. Problem Formulation
4. Method
5. Training Protocol
6. Benchmarks and Metrics
7. Experiments
8. Limitations
9. Conclusion

## 13. 最后的判断

如果你真想冲主会，论文必须围绕下面这句话构建：

**我们解决的不是“预测未来”，而是“在没有 counterfactual GT 的情况下，学习稀疏单车干预引发的因果一致、最小必要、闭环稳定的多车反事实响应”。**

这句话站住了，论文方向就站住了。
