# CounterPhys：多智能体交互世界模型重构方案（2026-04-12）

## 1. 问题重定义

当前仓库里的 `forecast -> response -> render` 链路，核心假设是：

- 先给定插入车未来轨迹
- 再让每个邻车分别输出一个响应轨迹

这不是一个真正的多智能体决策模型，只是“目标车条件下的局部响应预测”。

如果目标是：

- 在场景中插入或编辑一辆车
- 让其他车根据这辆车的行为重新决策
- 这些车之间还会继续相互影响

那么问题应当改写成：

`conditional multi-agent world model / sim-agent learning`

更具体地说，是：

- 输入：场景历史、地图、被控制车辆的条件信息
- 输出：所有相关交通参与者在闭环 rollout 中的联合未来
- 要求：交互真实、可控、可闭环评估、可接回渲染系统

## 2. 对当前仓库的判断

当前代码里真正应该保留的只有三部分：

1. `OmniRe / rendering` 资产与视频编辑底座
2. benchmark / render / compare 这些实验壳子
3. “被控制目标车”这件事的任务定义

当前应该推翻重做的部分：

1. `export_waymo_interaction_dataset.py`
   - 现在只是从单个 `scene_dir` 导出目标车 + 邻车片段
   - 没有真实 WOMD 级别的数据管线
   - 没有场景级闭环表示
2. `CounterPhysResponseDataset` + `ResponseMLP`
   - 本质是“单邻车条件回归”
   - 不建模 agent-agent 联合一致性
3. `CounterPhysWayformerOfficialDataset`
   - 虽然比 MLP 强，但仍然是“把某个邻车当中心，预测它的 future”
   - 不是联合 sim-agent policy
   - 也不是闭环 rollout policy

结论：

- 渲染链保留
- 交互预测训练链需要改成“场景级、闭环、条件化”的训练与评测系统

## 3. 外部研究与开源工作：按用途分组

### 3.1 最贴合你这个任务的研究定义

#### Conditional Behavior Prediction

Waymo 在 2021 年的 Conditional Behavior Prediction 直接研究了与你当前任务最接近的问题：给定 ego/query 车的未来轨迹，预测其他车在该条件下的未来分布。

这条线的意义是：

- 它明确支持“改一辆车，看别人怎么变”
- 比普通 motion forecasting 更接近 CounterPhys 的任务定义
- 但它还不是完整闭环 sim-agent

适合拿来定义你论文的任务形式，而不是直接拿来做最终工程底座。

### 3.2 做联合预测的基础模型

#### Scene Transformer

Scene Transformer 的价值在于：

- 直接做多车联合预测
- 一个统一模型支持 joint prediction 和 conditioned prediction
- 很适合作为“从单车 response 升级到 scene-level prediction”的概念原型

不足：

- 更偏 open-loop
- 工程生态不如后来的 challenge 代码成熟

#### MTR / MTR++

MTR 是 Waymo motion challenge 的强基线，代码公开、生态成熟。

价值：

- 数据处理、训练、Waymo eval 非常成熟
- MTR++ 明确支持 multi-agent motion prediction
- 很适合当第一个严肃 baseline

不足：

- 默认重点还是 open-loop forecasting
- 不天然支持“控制一辆车，闭环滚动重规划”

#### Wayformer

Wayformer 是简单高效的 attention-based motion forecasting 基线，后续大量工作都会拿它做 backbone。

价值：

- 结构干净
- 适合做 controlled ablation
- 你仓库里已经有一版 UniTraj/Wayformer 适配经验

不足：

- 当前仓库的 Wayformer 用法还是“单邻车 response 预测”
- 不是完整 sim-agent policy

### 3.3 真正朝 sim-agent / 闭环模拟走的开源路线

#### Waymax

Waymax 是 Waymo 官方 JAX 模拟器，明确支持：

- open-loop behavior prediction
- closed-loop simulation
- planning / sim agent research

它非常重要，因为它给了你：

- 官方 WOMD 对齐的数据表示
- 闭环 rollout 环境
- 和 Sim Agents 评测更一致的接口

如果你要认真做“其他车重新规划”，Waymax 基本应该是主评测环境。

#### TrafficBots / TrafficBots V1.5

TrafficBots 把 traffic simulation 明确写成 world model；V1.5 则是 2024 WOSAC 第 3 名开源实现。

价值：

- 明确做 closed-loop traffic agent simulation
- 有公开训练、验证、测试代码
- 已经被 Waymo Sim Agents Challenge 验证过

工程代价：

- README 里明确写了训练与评测都较重
- 作者给出的参考配置是 4 张 RTX 4090，训练至少约 5 天

如果你要一个“不是最新但可靠、完整、公开”的 sim-agent 起点，TrafficBots V1.5 是很强的选择。

#### SMART

SMART 把多智能体模拟写成 next-token prediction，并公开了 WOSAC / WOMD 的训练与评测代码。

价值：

- tokenized policy，适合做统一离散动作建模
- 既可做 sim agents，也能做 planning side 的延展
- README 给了完整 Waymo 预处理、训练、评测流程

不足：

- 训练仍然偏重
- 需要适应 token vocabulary 和其工程栈

#### CAT-K

CAT-K 是 2025 CVPR Oral，对 tokenized traffic model 做 closed-loop supervised fine-tuning。

价值：

- 它说明仅靠 open-loop BC 不够，必须做 closed-loop fine-tuning
- 作者公开了训练、fine-tuning、local validation 和 WOSAC submission 流程
- README 明确给了从 BC pre-train 到 CLSFT 的两阶段方案

现实意义：

- 这条线很适合当你的第二阶段升级路径
- 先训练一个可用的 closed-loop world model
- 再做 closed-loop fine-tuning，减少 rollout 偏移

#### ProSim

ProSim 是 2024 的 promptable closed-loop traffic simulation。

价值：

- 支持数值、类别、文本 prompt 控制 agent 行为
- 非常契合你后面“语言 / 稀疏控制 / 高层动作条件”这条线
- 官方 repo 提供 demo 数据和预训练模型入口

不足：

- 更偏“通用 promptable simulator”
- 直接接进你当前 repo 的成本高于 TrafficBots / SMART

更适合作为第二篇或第二阶段，而不是第一阶段起步。

#### InterSim

InterSim 是显式 relation modeling 的 closed-loop simulator。

价值：

- 很适合做 planner stress test
- 有闭环环境和默认 relation predictor

不足：

- 代码栈偏老
- 默认 predictor 依赖单独权重与编译步骤
- 更像 simulator / planner testbed，不是最好的训练主线

所以它适合做对照环境，不适合当主训练框架。

#### CtRL-Sim

CtRL-Sim 用 offline RL 训练 reactive and controllable agents，并基于 Nocturne 生成带 reward 标注的数据。

价值：

- 强调 controllability
- 强调 closed-loop reliability
- 明确说明 supervised behavior models 在 test-time 会受分布偏移影响，因而引入 RL fine-tuning

不足：

- 工程栈更重
- 需要 Nocturne / offline RL 数据准备
- 比 TrafficBots / SMART 更像第二阶段研究扩展

### 3.4 更偏“生成完整环境 / 长尾场景”的新方向

#### Scenario Dreamer

Scenario Dreamer 是 2025 的 fully data-driven generative simulator。

价值：

- 不只是生成 agent behavior，还能生成初始场景
- 支持大环境扩展、inpainting、GPUDrive 集成

不足：

- 问题比你当前目标更大
- 如果现在上这条线，会把任务从“交互响应”扩大到“完整场景生成”

建议只作为后续方向，不作为第一阶段主线。

#### VBD

VBD 把 generalized traffic simulation 写成 diffusion-based controllable scenario generation。

价值：

- 强交互
- 可做 inference-time scenario editing

不足：

- 更偏 scenario generation / diffusion policy
- 落地复杂度高于 TrafficBots / SMART / ProSim

### 3.5 可作为辅助标签与数据增强的资源

#### WOMD / Sim Agents / Interaction Prediction

截至 2026-04-12，Waymo 官方说明：

- 2026 年没有新的正式 challenge
- 但 leaderboards 仍然开放

这意味着：

- 你的 benchmark 仍然应围绕 Waymo Motion / Interaction Prediction / Sim Agents
- 但不必被比赛日程绑住

#### CausalAgents Labels

Waymo 已公开 CausalAgents 标签和 benchmark 方向。

它对你非常有用，因为可以：

- 筛出真正“会影响其他车行为”的 causal neighbors
- 用作交互样本挖掘
- 用于鲁棒性训练和 data augmentation

#### WOMD-Reasoning

WOMD-Reasoning 是 2024/2025 的大规模语言问答与交互意图推理数据。

它不是主训练集，但很适合：

- 训练语言到高层控制接口
- 做 interaction / intention 辅助监督
- 给未来 ProSim-style prompting 铺路

## 4. 推荐的总体技术路线

### 结论版

第一阶段不要直接上 diffusion，也不要继续修当前单邻车 response baseline。

推荐主线：

1. 用 WOMD 建立正式场景级数据管线
2. 先训练一个 conditional joint predictor / sim-agent BC 模型
3. 再做 closed-loop fine-tuning
4. 最后把输出接回 OmniRe 渲染链

### 我推荐的具体组合

#### 主训练框架

优先级：

1. `SMART / CAT-K` 路线
2. `TrafficBots V1.5` 路线
3. `ProSim` 路线

理由：

- `SMART / CAT-K`
  - 最接近当前“统一建模、闭环 rollout、已验证有效”的公开强路线
  - 2025 有 closed-loop fine-tuning 的明确方法
- `TrafficBots V1.5`
  - 开源完整度高
  - 是可靠的 sim-agent baseline
- `ProSim`
  - 很适合长远的 promptable control
  - 但第一阶段接入成本更高

#### 主评测环境

优先级：

1. `Waymax`
2. `WOSAC / Waymo local validation pipeline`
3. `你当前 render benchmark`

#### 当前仓库中的保留项

保留：

- render / compare / benchmark manifest
- target car sparse control / language bridge 任务接口
- mesh insertion / OmniRe 资产系统

替换：

- 所有 `response_mlp`
- 所有 rule-based `hold / resume`
- 当前“每个邻车单独预测”的数据结构作为主训练格式

## 5. 新任务定义：你真正该训练什么模型

### 5.1 输入

场景级输入：

- 地图 polyline / lane graph
- 全体 agent 历史状态
- traffic light / lane relation / route 信息

控制输入：

- 被编辑车辆 ID
- 被编辑车辆未来轨迹，或稀疏控制点
- 可选高层动作标签：插入、变道、左转、加塞、减速等
- 可选文本提示

### 5.2 输出

输出不应该只是“邻车 future”。

应该输出：

- 全部相关 agent 在未来 `T` 步的联合 rollout
- 每一步 agent state
- 置信度 / 多样性样本
- 可选 interaction latent / control latent

### 5.3 训练目标

第一阶段：

- imitation / behavior cloning
- joint trajectory likelihood
- scene consistency

第二阶段：

- closed-loop fine-tuning
- collision / offroad / route / realism 约束

### 5.4 最关键的建模决定

你必须在两种建模方式中选一个主线：

#### A. Scene-level joint rollout policy

每一步同时预测所有 agent 下一步动作或短 horizon future。

优点：

- 最符合“每车独立决策再交互”
- 天然闭环

缺点：

- 工程复杂
- 训练更重

#### B. Conditional joint forecast with receding-horizon replanning

模型一次输出短 horizon 联合 future，然后按固定频率重规划。

优点：

- 更容易从 forecasting 代码迁移
- 能较快接入 render

缺点：

- 本质是“forecasting + replanning”
- 不如真正 step-wise policy 自然

建议：

- Phase 1 用 B
- Phase 2 升级到 A 或 A/B 混合

## 6. 数据方案

### 6.1 主数据集

主数据集建议直接采用：

- Waymo Open Motion Dataset v1.3.x 做训练素材
- Waymo Sim Agents / Interaction Prediction 任务做评测对齐

理由：

- 你当前 repo 已经在 Waymo / scene23 生态里
- Waymo 的 task 定义最接近你要做的目标
- Waymax / WOSAC / Interaction Prediction / CausalAgents / WOMD-Reasoning 都可以共用

### 6.2 样本构造方式

不要再导出“target + 单邻车”样本。

应该导出场景级样本：

- `scene_context`
- `controlled_agent_id`
- `controlled_future`
- `other_agents_history`
- `map_features`
- `gt_joint_future`
- `causal_neighbor_mask`
- `interaction_pair_labels`

### 6.3 样本筛选

训练时应重点采样：

- merge / cut-in / unprotected turn / lane change / intersection negotiation
- min TTC 小、相对速度高、距离近的样本
- CausalAgents 标注为 causal 的样本

否则模型会学成“多数时候 everyone keep going”。

### 6.4 数据增强

建议做四类增强：

1. agent dropout
2. map perturbation / route perturbation
3. controlled-future perturbation
4. causal-focused hard negative mining

## 7. 模型方案

## 7.1 第一阶段最推荐的最小可行模型

### Model A：Conditional Joint Transformer

输入：

- scene history tokens
- map tokens
- controlled future tokens

输出：

- 所有相关车辆未来轨迹

实现建议：

- 直接基于 SMART 或 TrafficBots 的 scene-level 表示改
- 增加 `controlled_agent_id` 与 `controlled_future` token
- 训练 open-loop + short closed-loop rollout

这是我最推荐的第一版。

### Model B：Tokenized sim-agent policy

如果直接走 SMART / CAT-K 路线，则输出是离散化行为 token / motion token。

优点：

- 更容易做闭环 rollout
- 更容易做 CAT-K fine-tuning

缺点：

- 接你当前连续轨迹渲染链时，要做 token-to-trajectory 解码

### Model C：Promptable multi-agent simulator

这是 ProSim 路线：

- 数值条件、类别条件、文本条件统一输入
- 适合未来语言驱动编辑

不建议第一版直接做。

## 7.2 不建议作为第一版主线的方案

不建议：

- 继续堆 MLP / per-neighbor predictor
- 先做 diffusion
- 先做 full scenario generation
- 先做 RL from scratch

这些都会让你在真正闭环建模之前先把工程复杂度拉满。

## 8. 训练方案

### Phase 0：重建数据管线

目标：

- 从 WOMD 场景 proto 导出场景级 joint samples
- 支持 controlled-agent masking
- 支持 causal / interaction mining

产物：

- `counterphys_womd_joint_samples/`
- 训练/验证切分
- case manifest

### Phase 1：Open-loop conditional joint BC

目标：

- 给定 controlled future，预测 joint future

损失：

- ADE / FDE / NLL / token CE
- collision-aware auxiliary loss
- route / lane consistency loss
- interaction consistency loss

产物：

- 第一版 joint response model
- 能导出 `forecast.json`

### Phase 2：Closed-loop rollout training

目标：

- 用短 horizon receding-horizon rollout 缓解 exposure bias

方法：

- teacher forcing + scheduled sampling
- rollout consistency loss
- closed-loop local validation

### Phase 3：Closed-loop fine-tuning

推荐直接参考 CAT-K / RL fine-tuning 思路。

两条可选路线：

1. `CAT-K style CLSFT`
2. `RL fine-tuning in Waymax`

建议先做 1，再看是否需要 2。

### Phase 4：接回渲染链

输出格式统一到当前 render 系统：

- target edited trajectory
- all-agent predicted trajectories
- visibility / scene id mapping
- optional interaction summary

## 9. 评测方案

评测必须分三层。

### 9.1 Open-loop forecasting 指标

- minADE / minFDE
- joint metrics
- interaction pair metrics

### 9.2 Closed-loop sim-agent 指标

参考 WOSAC / Waymax：

- collision
- distance to road edge / offroad
- speed / accel realism
- distributional realism
- diversity

### 9.3 CounterPhys 特有指标

你自己的论文必须补充三类指标：

1. `target adherence`
   - 被控制车是否真的跟随用户指定 future
2. `response plausibility`
   - 其他车是否作出合理反应
3. `render consistency`
   - 预测输出接回 OmniRe 后是否稳定

还应做：

- `oracle future vs partial-control future`
- `rule vs learned vs closed-loop fine-tuned`
- `weak interaction vs strong interaction case`

## 10. 我建议你现在就执行的工程路线

### 方案选择

如果目标是“尽快训出第一个靠谱模型”，我建议：

#### 主线

- 数据：WOMD + CausalAgents
- 模型：SMART 或 TrafficBots V1.5 改成 controlled-agent conditional version
- 闭环：Waymax / WOSAC 风格验证
- 输出：接回当前 CounterPhys render

#### 语言扩展

- 先不做
- 后续再用 WOMD-Reasoning / ProSim-Instruct 接

### 近期 8 周计划

#### Week 1-2

- 重写数据导出
- 目标：从 WOMD 导出场景级条件样本，不再使用单邻车格式

#### Week 3-4

- 跑通 `conditional joint BC`
- 先拿 SMART 或 TrafficBots backbone 改出 controlled future 条件接口

#### Week 5

- 做 open-loop benchmark
- 看 interaction-rich subset 上是否优于当前 rule / MLP / Wayformer-response

#### Week 6

- 接 Waymax closed-loop validation
- 开始看 rollout 偏移、碰撞、offroad

#### Week 7

- 做 CAT-K style closed-loop fine-tuning 或短 horizon rollout fine-tuning

#### Week 8

- 输出可视化案例
- 接回 OmniRe 视频渲染
- 做论文图和 benchmark case

## 11. 你现在最该做的三个具体动作

1. 停止继续修当前 `response_mlp / per-neighbor predictor`
2. 新建 WOMD 场景级 joint sample 导出器
3. 选定一个开源主干：`SMART/CAT-K` 或 `TrafficBots V1.5`

## 12. 我的明确建议

如果只给一个最终建议：

- 第一选择：`SMART -> CAT-K` 这条线
- 第二选择：`TrafficBots V1.5`
- 第三选择：`ProSim` 作为后续 promptable 扩展

原因：

- 你要的不是普通 trajectory prediction
- 你要的是“修改一个 agent 后，其他 agent 在闭环里重新决策”
- 这件事在 2024-2025 最像样的公开技术路线，已经从 forecasting 转到 sim-agent / closed-loop fine-tuning 了

所以对这个 repo 最合理的重构方向是：

`CounterPhys = controllable agent editing + closed-loop multi-agent world model + physically grounded rendering`

而不是：

`CounterPhys = target future + heuristic neighbor response`

## 13. 参考来源

- Waymo Motion dataset / challenge pages:
  - https://waymo.com/intl/it/open/data/motion/
  - https://waymo.com/open/challenges/
  - https://waymo.com/blog/2025/03/2025-waymo-open-dataset-challenges/
- Waymo research:
  - https://waymo.com/research/scene-transformer-a-unified-architecture-for-predicting-multiple-agent-trajectories/
  - https://waymo.com/research/identifying-driver-interactions-via-conditional-behavior-prediction/
  - https://waymo.com/research/the-waymo-open-sim-agents-challenge/
  - https://waymo.com/research/improving-agent-behaviors-with-rl-fine-tuning-for-autonomous-driving/
  - https://waymo.com/intl/fil/research/causalagents-a-robustness-benchmark-for-motion-forecasting-using-causal/
  - https://waymo.com/research/symphony-learning-realistic-and-diverse-agents-for-autonomous-driving-simulation/
- Open-source repos / papers:
  - https://github.com/waymo-research/waymax
  - https://github.com/zhejz/TrafficBotsV1.5
  - https://github.com/rainmaker22/SMART
  - https://github.com/NVlabs/catk
  - https://github.com/Ariostgx/ProSim
  - https://github.com/Tsinghua-MARS-Lab/InterSim
  - https://github.com/facebookresearch/nocturne
  - https://github.com/montrealrobotics/ctrl-sim
  - https://github.com/princeton-computational-imaging/scenario-dreamer
  - https://github.com/sshaoshuai/MTR
  - https://github.com/KIT-MRT/future-motion
- Additional data resources:
  - https://waymo.com/intl/fil/open/download/
  - https://arxiv.org/abs/2407.04281
