# CounterPhys 反事实相关工作对照表

## 结论先行

“反事实”在自动驾驶里已经被做过，不是一个新词。

因此，论文不能把新意写成：

- 我们做反事实预测
- 我们做反事实仿真
- 我们做反事实视频编辑

这些都太宽，且都已有相邻工作。

真正有机会的，不是“是否反事实”，而是：

**哪一种反事实设定还没有被系统解决。**

本表的目的就是把这件事说清楚。

## 一、已经被做过的问题

| 类别 | 代表工作 | 已经解决了什么 | 为什么你不能再直接写这个 |
|---|---|---|---|
| 条件式他车响应预测 | Waymo Conditional Behavior Prediction | 给 ego 一个查询 future，预测其他车如何响应 | 这是最直接的“ego 改了，别人会怎样”的先例 |
| 条件式联合轨迹预测 | Scene Transformer | 对 agent future 进行条件化 joint prediction | “条件控制下多车未来预测”已不是新问题 |
| 可控多智能体预测 | MotionDiffuser | 用条件/约束控制 joint future sample | “controllable multi-agent forecasting” 已有人做 |
| 显式交互闭环仿真 | InterSim | 通过显式关系建模做交互式 traffic simulation | “交互式闭环 response” 不是空白 |
| 强 sim-agent 主干 | TrafficBots V1.5 | 多车闭环 rollout，训练/评测链完整 | 单纯接强 backbone 不构成新意 |
| tokenized sim agents | SMART / CAT-K | 更强 closed-loop sim，尤其 CAT-K 引入 closed-loop fine-tuning | “我们也做闭环 sim” 不够新 |
| promptable traffic sim | ProSim / CtRL-Sim | 用文本/指令/条件控制 agent 行为 | “有条件地控制交通 agent” 已被打开 |
| 因果 agent 归因 | CausalAgents | 研究哪些 agent 真正因果影响场景 | “找谁该响应”本身已有相邻工作 |
| 责任/反事实解释 | Counterfactual Responsibility | 用 counterfactual 做责任归因和解释 | “反事实解释行为” 也不是空白 |
| 驾驶视频编辑 | DriveEditor / HorizonForge | 对驾驶场景进行可控编辑与渲染 | “编辑 driving scene” 已有成熟邻近工作 |
| 真实感闭环仿真 | HUGSIM | 将 photo-realism 和 closed-loop sim 结合 | “高真实感仿真” 也已有代表作 |

## 二、这些问题为什么不够你写主会

### 1. 只写“反事实预测”

不够，因为 CBP、Scene Transformer、MotionDiffuser 这些已经覆盖了大半个故事。

### 2. 只写“多车闭环响应”

不够，因为 InterSim、TrafficBots、SMART、CAT-K 都已经在做。

### 3. 只写“视频编辑里引入行为预测”

不够，因为这更像系统整合，不像独立方法贡献。

### 4. 只写“因果谁影响谁”

不够，因为 CausalAgents 和 responsibility 方向已经开过路。

## 三、真正还没被完整覆盖的组合

下面这些不是单点，而是组合。

恰恰是这些组合，才是你还有空间的地方。

| 候选问题 | 现有工作覆盖情况 | 为什么还有空间 |
|---|---|---|
| 稀疏控制下的反事实多车响应 | 部分做过，但大多假设更强条件或 full future | `sparse control` 比 full future 更接近真实编辑场景 |
| 反事实响应中的 affected-agent 选择 | 有因果归因、有交互预测，但通常不把两者合成统一模块 | 还缺“先决定谁该变，再决定怎么变”的系统方案 |
| 最小必要变化的反事实响应 | 现有 sim/prediction 方法常常全场重写或过保守 | “不要改太多” 现在不是主流目标函数 |
| 没有 counterfactual GT 的训练协议 | 大家做条件预测，但对真正 intervention 后世界缺监督 | 这是一个很硬的研究难点 |
| vector-domain response 到真实视频编辑的统一闭环 | 预测和编辑社区分裂，少有论文完整跨过去 | 这是你当前仓库最大的系统优势 |

## 四、你应该避开的题目写法

下面这些题目/问题表述都太危险。

### 危险写法 A

`Counterfactual Multi-Agent Prediction for Driving`

问题：

- 太泛
- 太像已有预测工作
- 审稿人会直接联想到 CBP / Scene Transformer / MotionDiffuser

### 危险写法 B

`Interactive Traffic Simulation for Driving Scene Editing`

问题：

- 太像系统整合
- 容易被问“和 InterSim / TrafficBots / HUGSIM 区别是什么”

### 危险写法 C

`Physically Plausible Counterfactual Driving Video Editing`

问题：

- 会被质疑主贡献到底在视频编辑还是行为建模
- “physically plausible” 太大太散

## 五、你真正还能打的三个具体问题

## 方向 1：谁该响应

### 研究问题

给定对目标车的稀疏干预，如何只选出真正应该发生响应的 agent，而不是默认所有车都重规划？

### 为什么有空间

- CausalAgents 做的是因果归因 benchmark，不是编辑任务
- sim-agent 模型通常直接 jointly rollout，不显式做 affected-agent selection

### 这条线最像什么

`counterfactual causal attribution for editable driving scenes`

### 风险

- 单独拿它写，可能更像一个分析/辅助模块，不够撑整篇主会

## 方向 2：响应多少才合理

### 研究问题

给定目标车干预后，如何生成“最小必要”的闭环响应，而不是全场重写、也不是过度保守？

### 为什么有空间

- 现有方法大多优化 realism / safety / likelihood
- 很少显式优化 `minimality`

### 这条线最像什么

`minimal-change counterfactual response`

### 风险

- 如果只讲 minimality，容易被问是不是工程性 regularizer

## 方向 3：没有 counterfactual GT 怎么学

### 研究问题

真实日志里没有 intervention 后的世界，如何在 observational logs 上训练 sparse-intervention counterfactual response 模型？

### 为什么有空间

- 这是最根本的问题
- 也是最像方法贡献的问题

### 这条线最像什么

`counterfactual response learning from logged driving scenes`

### 风险

- 训练协议要设计得很扎实，否则会显得不够可信

## 六、最推荐的论文问题

如果只能选一个，我推荐你把主问题写成下面这个组合：

**Sparse-Intervention Counterfactual Response with Causal Agent Selection and Minimal-Change Closed-Loop Rollout**

拆开看，就是三件事：

1. `Sparse intervention`
   - 不是假设完整 target future 已知

2. `Causal agent selection`
   - 不是所有车都该变

3. `Minimal-change rollout`
   - 该变的车要合理变，不该变的车尽量别乱动

这个组合有三个优点：

- 和已有工作最容易区分
- 和你现在的系统资产最匹配
- 可以同时解释 vector-domain 实验和视频编辑应用

## 七、你论文里的“gap”应该怎么写

建议用下面这种逻辑。

### 现有预测工作的问题

它们通常假设较强条件，或者仅关注条件未来的准确性，
但并不回答：

- 哪些 agent 应该真正响应
- 响应范围该有多小
- 没有 counterfactual GT 时如何稳定学习

### 现有 sim-agent 工作的问题

它们擅长闭环仿真，但通常不针对：

- 单目标稀疏干预
- 可解释的受影响 agent 选择
- 最小必要响应约束

### 现有编辑工作的问题

它们擅长视觉编辑和渲染，
但通常默认更强的未来控制信息，
也没有系统建模受控单车引发的多车闭环反应。

### 因此你的 gap

**现有工作缺少一个统一框架，用于在真实捕获驾驶场景中，从稀疏单车干预出发，学习因果一致、最小必要、闭环稳定的多车反事实响应，并将其落回真实场景编辑。**

## 八、如果要写成主会论文，贡献应该是什么

建议贡献写成下面三条。

### 贡献 1

提出 `sparse-intervention counterfactual response` 任务与 benchmark。

### 贡献 2

提出 `causal selection + minimal-change closed-loop rollout` 的训练/推理框架。

### 贡献 3

证明该方法不仅改善 vector-domain 的反事实 realism，也能驱动更可信的 driving scene editing。

## 九、主会与非主会边界

## 不够主会的版本

- 只是把 TrafficBots 接进编辑系统
- 只是加一点 response heuristics
- 只是做几个好看视频

## 开始像主会的版本

- 明确提出一个新的问题组合
- 有自己的训练协议或目标函数
- 有强对比实验
- 有清楚的失败模式分析

## 十、最重要的判断

`Counterfactual` 本身已经有人做过。

但下面这个组合，我目前没有看到成熟代表作：

**Sparse intervention + causal affected-agent selection + minimal-change closed-loop response + real-scene editing grounding**

这就是你现在最值得打的空缺。

## 关键参考

- Waymo Conditional Behavior Prediction  
  https://waymo.com/research/identifying-driver-interactions-via-conditional-behavior-prediction/

- Scene Transformer  
  https://waymo.com/research/scene-transformer-a-unified-architecture-for-predicting-multiple-agent-trajectories/

- MotionDiffuser  
  https://arxiv.org/abs/2306.03083

- CausalAgents  
  https://arxiv.org/abs/2207.03586

- Simulation-Based Counterfactual Causal Discovery on Real World Driver Behaviour  
  https://arxiv.org/abs/2306.03354

- Interpretable Trajectory Prediction for Autonomous Vehicles via Counterfactual Responsibility  
  https://saferobotics.princeton.edu/research/responsibility/

- InterSim  
  https://arxiv.org/abs/2210.14413

- TrafficBots V1.5  
  https://arxiv.org/abs/2406.10898

- SMART  
  https://arxiv.org/abs/2405.15677

- CAT-K  
  https://arxiv.org/abs/2412.05334

- ProSim  
  https://arxiv.org/abs/2409.05863

- CtRL-Sim  
  https://arxiv.org/abs/2403.19918

- DriveEditor  
  https://arxiv.org/abs/2412.19458

- HorizonForge  
  https://arxiv.org/abs/2602.21333

- HUGSIM  
  https://arxiv.org/abs/2412.01718
