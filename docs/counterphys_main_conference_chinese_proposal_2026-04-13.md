# CounterPhys 主会论文中文提案

## 一、这篇论文到底想解决什么问题

这篇论文不应该再写成一个宽泛的问题，比如：

- 多智能体轨迹预测
- 反事实预测
- 驾驶视频编辑
- 受控车辆插入后的多车响应

这些表述都不够精准，而且各自都有大量相关工作。

如果要冲主会，必须把问题收得更硬、更具体，也更像一个真正没有被解决好的科学问题。

我建议最终把问题定义为：

**在真实驾驶场景中，给定对单个目标车辆的稀疏反事实干预，如何在没有反事实真实标签的情况下，学习其他交通参与体因果一致、最小必要、闭环稳定的联合响应，并将该反事实结果落回真实场景编辑。**

这句话可以拆成五个关键词：

- 稀疏干预
- 反事实响应
- 因果一致
- 最小必要变化
- 真实场景编辑落地

这五个词组合起来，才是这篇论文的核心。

## 二、为什么这个问题值得做

### 1. 现有编辑方法控制条件太强

很多 driving scene editing 工作默认所有目标未来都是已知的。

但真实使用中，用户往往不会提供完整未来，只会给：

- 少量控制点
- 高层动作意图
- 插入位置
- 一个大概的行为方向

也就是说，现实中的编辑往往是“部分控制”，而不是“完整控制”。

### 2. 现有预测/仿真方法不回答“谁该变、变多少”

现有多智能体预测和闭环仿真方法，确实已经能生成多车未来，
但它们通常没有明确回答两个关键问题：

- 哪些 agent 真正应该因为目标车的干预而响应？
- 哪些 agent 不应该被无端改写？

在你的任务里，如果模型一受干预就把全场交通都重写，
哪怕没有碰撞，也不是一个可信的反事实结果。

### 3. 真实日志里没有干预后的世界

这是整个问题里最难、也最像研究贡献的地方。

在真实 driving logs 中，我们只能看到：

- 原始世界发生了什么

看不到：

- “如果当时这辆车晚一点转弯”
- “如果当时这辆车提前并线”
- “如果这里插入一辆受控车辆”

之后其他车会怎么变。

也就是说，这个问题没有标准监督标签。

这就使它比普通预测问题更难，也更值得研究。

### 4. 这个问题天然连接两个社区

这个问题正好连接了两个目前相对割裂的方向：

- 多智能体行为建模 / sim agents
- 驾驶场景编辑 / 视频编辑

如果论文做得好，它的价值不只是一个预测模型，而是：

- 对自动驾驶仿真有意义
- 对编辑式数据生成有意义
- 对视频级反事实场景构造有意义

## 三、为什么“反事实”本身不够新

这一点必须先讲清楚。

“反事实”不是没人做过，已经做过，而且不少。

比如：

- Waymo 的 Conditional Behavior Prediction 已经在研究“ego future 改了，其他车如何响应”
- Scene Transformer 已经做条件式联合未来预测
- MotionDiffuser 已经做可控多智能体 future generation
- CausalAgents 已经在研究哪些 agent 真正具有因果影响
- InterSim / TrafficBots / SMART / CAT-K 已经做闭环 traffic simulation
- DriveEditor / HorizonForge 已经做可控 driving scene editing

所以论文不能写成：

- 我们做反事实预测
- 我们做反事实仿真
- 我们做反事实编辑

这些都太泛。

真正有空间的是更具体的组合问题：

**稀疏单车干预 + 因果响应归因 + 最小必要变化 + 闭环稳定 + 真实场景编辑落地**

这个组合目前仍然有明显空缺。

## 四、论文真正的研究问题

我建议论文里把研究问题写成下面三个连续的问题。

### 问题 1：谁应该响应

给定目标车的稀疏干预后，不是所有车都需要改变未来。

论文要回答：

**如何识别真正应该因为该干预而响应的 agent？**

这对应“因果归因”。

### 问题 2：响应应该有多大

即使某些车应该响应，也不意味着它们应该被大幅改写。

论文要回答：

**如何让响应尽量小，但又足以避免冲突并保持合理？**

这对应“最小必要变化”。

### 问题 3：没有反事实标签怎么学

真实数据里没有 intervention 后的真世界。

论文要回答：

**如何在只有 observational logs 的情况下，训练出这种反事实响应能力？**

这对应“训练协议设计”。

如果这三个问题都能回答好，这篇论文就有了真正的中心。

## 五、建议的论文标题方向

建议从下面几个标题方向里选，不要跑偏。

### 方向 A

`CounterPhys: Sparse-Intervention Counterfactual Response for Editable Driving Scenes`

优点：

- 最稳
- 问题导向清晰
- 不容易夸大

### 方向 B

`Learning Causally Minimal Counterfactual Response for Editable Driving Scenes`

优点：

- 强调方法新意
- 强调 minimal-change

风险：

- “causally minimal” 这个词比较硬，实验必须撑得住

### 方向 C

`Controlled-Agent Counterfactual World Models for Driving Scene Editing`

优点：

- 听起来更强

风险：

- 更容易被问“你的 world model 到底比现有 sim-agent 新在哪”

我建议初稿先用 A。

## 六、论文核心贡献应该怎么写

整篇论文建议只写三条核心贡献。

### 贡献 1：提出新任务

我们提出 `sparse-intervention counterfactual response` 任务，
研究在仅给定目标车辆稀疏干预的条件下，
如何生成其他交通参与体的联合反事实响应，
并最终驱动真实驾驶场景编辑。

### 贡献 2：提出新方法/新训练协议

我们提出一个由 `causal affected-agent selection` 和
`minimal-change closed-loop rollout` 组成的反事实响应框架，
并设计了一个在没有反事实真实标签条件下可训练的协议。

### 贡献 3：提出新评测

我们建立统一评测框架，同时衡量：

- 目标控制一致性
- 受影响 agent 识别精度
- 响应最小性
- 闭环真实性
- 视频层面的反事实编辑可信度

## 七、方法应该长什么样

建议方法整体叫：

`CounterPhys-CIR`

即：

`Counterfactual Intervention Response`

方法建议由四个模块组成。

### 1. 稀疏干预编码器

输入：

- target id
- sparse anchors
- maneuver token
- speed/timing intent

输出：

- intervention embedding

作用：

- 把不同形式的局部控制统一到一个条件表示中

### 2. 稠密目标计划构造器

因为下游 world model 更适合接收稠密状态序列，
所以先把 sparse control densify 成：

- `x, y, yaw, speed`

这一部分不需要过度创新，但必须稳定可靠。

### 3. 受影响 agent 选择器

这是整篇论文的第一个关键模块。

它的目标是：

**从全场 agent 中找出真正应该因为该干预而响应的子集。**

输出可以包括：

- affected probability
- affected mask
- interaction type

这样模型就不会默认“全场一起改”。

### 4. 最小变化闭环响应模型

以强 sim-agent backbone 为基础：

- 第一版用 TrafficBots V1.5
- 之后可迁移到 SMART / CAT-K

关键不是 backbone 本身，而是：

- 目标车在 rollout 中被外部 target plan 强制覆盖
- 受影响 agent 允许自由响应
- 未受影响 agent 被强约束接近原始未来

这一步让模型学会：

- 该变的车要合理变
- 不该变的车尽量别动

## 八、训练为什么是这篇论文最难的点

因为真实日志没有反事实标签。

这意味着你不能像普通监督学习那样直接训练：

- 输入干预
- 输出干预后真未来

因为这个“真未来”不存在。

所以必须设计一个可执行的替代训练策略。

## 九、建议的训练方案

建议训练分四阶段。

### 阶段 A：原始 backbone 预训练

目标：

- 在 WOMD/WOSAC 上获得稳定的 closed-loop sim baseline

### 阶段 B：identity intervention warm-up

做法：

- 从 target 的真实 future 中采样 sparse anchors
- densify 后基本等于原始真实 future

作用：

- 先让模型学会理解 sparse intervention 这个输入形式
- 不急着让模型做真正 counterfactual response

### 阶段 C：反事实扰动训练

对 target 加入可控扰动：

- speed perturbation
- timing perturbation
- lateral perturbation
- lane-change bias

同时训练：

- affected-agent selector
- minimal-change response

### 阶段 D：闭环 fine-tuning

对每个干预采样多组 rollout，
按 intervention-aware scoring 进行选择和 fine-tuning。

这一阶段的重点不是纯 imitation，
而是学会更符合“反事实逻辑”的响应。

## 十、数据怎么做

主训练数据建议：

- WOMD v1.2.0
- Waymax / WOSAC 做闭环评测
- optional：CausalAgents 作为因果相关辅助信息

### 关键点 1：不要一开始就用“任意插入新车”做主训练

这个设定虽然很酷，但训练太难、变量太多。

主训练建议先用：

- 原场景已有 target car
- 对其未来施加稀疏反事实扰动

这样更可控，也更容易构造 benchmark。

### 关键点 2：要自动构造 pseudo affected labels

因为没人告诉你谁该响应，
所以第一版要用启发式或 CausalAgents 来构造 pseudo labels。

例如：

- 与 target future 时空接近
- TTC 小于阈值
- 同车道/冲突区
- merge / intersection conflict

## 十一、实验应该怎么设计

实验一定要分成两层。

### 第一层：vector-domain 主实验

这才是论文主战场。

要在 WOMD/Waymax 上做：

- control fidelity
- affected-agent precision/recall
- minimality
- collision / offroad / wrong-way
- closed-loop realism

### 第二层：video-grounded 验证

这部分用现有 scene23 和可编辑场景链路做。

作用：

- 证明方法不只是向量域好看
- 而是真的能驱动真实场景编辑

注意：

视频实验是强应用验证，不是训练主任务。

## 十二、必须做的消融

如果想过主会，消融必须非常有说服力。

至少要做：

- 不做 affected-agent selector
- 不做 minimal-change regularization
- 不做 closed-loop rollout selection
- full future control 替代 sparse control
- 只做 vector-domain，不接视频验证

这些消融的目的，是把你的三个主张一一立起来。

## 十三、最小可投稿版本

如果以“做出一版能投的论文”为目标，
当前最现实的最小版本应包含：

- 一个稳定的 sim-agent backbone
- 一个 intervention dataset exporter
- 一个 affected-agent selector
- 一个 minimal-change rollout objective
- 一个 WOMD/Waymax benchmark
- 一个 scene23 video-grounded 可视化 benchmark

下面这些不必作为第一版必要条件：

- 文本控制
- 任意新车插入训练
- 端到端视频生成
- 超大规模 user study

## 十四、这篇论文最重要的句子

如果你后面要跟导师或合作者讲这篇论文，
最应该反复强调的是这句：

**我们解决的不是“预测未来”，而是“在没有反事实真实标签的情况下，学习稀疏单车干预引发的因果一致、最小必要、闭环稳定的多车反事实响应”。**

这句话站住了，这篇论文的中心就站住了。

## 十五、当前最建议的推进顺序

如果按现在这个主会方向推进，建议顺序是：

1. 先把 TrafficBots on WOMD 跑稳，形成 backbone baseline；
2. 做 intervention dataset exporter；
3. 做 affected-agent selector；
4. 做 minimal-change rollout loss；
5. 做 Waymax closed-loop benchmark；
6. 最后再接 scene23 渲染验证。

这样可以保证：

- 问题主线始终围绕论文核心
- 不会再陷入“系统很复杂但主问题不清晰”的状态

## 十六、最后的判断

这篇论文不是没有机会，
但必须非常严格地把问题收缩到一个真正像主会问题的中心上。

对你来说，最危险的不是做不出来，
而是做了很多东西，但没有一个清楚到足够让审稿人记住的主问题。

所以现在最重要的不是再加模块，
而是始终围绕这一点推进：

**谁该响应、响应多少、没有反事实标签怎么学。**
