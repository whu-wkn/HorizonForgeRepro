# CounterPhys：轨迹生成与多智能体交互计划

## 现在已经搞清楚的事

当前原型 [forecast_counterphys_sparse_control.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/forecast_counterphys_sparse_control.py) 不是学习式预测器，而是一个为了先打通链路的 rule-based 占位版本。它真正做的只有三件事：

1. 用 `sparse waypoints` 线性插值出目标车完整未来。
2. 用最近邻挑出若干邻车。
3. 用 `hold / resume` 规则让邻车做最简单的让行响应。

所以它只能证明接口是通的，不能代表论文里的最终预测模块。

## 真正要做的两层任务

### 第一层：目标车轨迹生成

输入可以是：

- 语言指令
- 稀疏控制点
- 高层动作标签（如直行 / 变道 / 插入）

输出是：

- 目标车未来 `T` 帧轨迹
- 对应 yaw / speed / acceleration

这层的作用是把用户意图转成一个可执行的候选未来。

### 第二层：多智能体交互响应

输入是：

- 目标车未来轨迹
- 周围邻车历史轨迹
- 场景局部上下文

输出是：

- 邻车未来响应轨迹
- 是否让行 / 跟车 / 保持 / 避让

这一层才是 CounterPhys 真正的研究重点。

## 为什么这层更重要

因为 HorizonForge 类方法通常默认所有车的完整未来都已经给定，而更真实的设定是：

- 用户只改一辆车
- 系统需要自动推断其他车怎么反应

所以论文主线应该是：

`partial control -> target future -> multi-agent response -> physically plausible rendering`

## 建议的数据形式

我已经新增了一个导出脚本：

- [export_waymo_interaction_dataset.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/export_waymo_interaction_dataset.py)
- 入口脚本：[run_export_counterphys_interaction_scene23.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_export_counterphys_interaction_scene23.sh)

这个脚本会把 Waymo 场景导出成训练多车交互预测器的样本：

- target vehicle 历史 / 未来
- top-k neighbor 历史 / 未来
- 每一帧 3D 位姿
- target 局部坐标系下的相对轨迹

当前建议的 sample 结构：

- `history_frames = 20`
- `future_frames = 30`
- `stride = 5`
- `neighbor_top_k = 8`

## 第一版模型建议

我建议不要一开始就上太重的 diffusion predictor，而是分两步：

### Step A：目标车轨迹生成

先做一个比较稳的条件预测器：

- 输入：历史 + 稀疏控制 / 语言编码
- 输出：目标车未来轨迹

这一步可以先做 deterministic 或多模态小模型。

### Step B：邻车交互响应

再做一个 interaction-aware predictor：

- 输入：目标车未来 + 邻车历史 + 相对位置
- 输出：邻车未来

模型可以先从 transformer / graph-based predictor 起步，不要一开始就追求大而复杂。

## 推荐的第一版论文范围

先只做：

- `vehicle insertion`
- `target future generation`
- `neighbor response prediction`

暂时不把所有动作类型都做满。

## 为什么 mesh / gaussian 的问题先放后面

你前面观察得对：

- mesh 在未见视角上更稳定
- 但它会丢掉原始高斯里已经有的细节和外观信息

这件事适合后面当作一个表示层优化方向，比如：

- mesh + gaussian residual
- observed-view gaussian preservation
- unseen-view mesh completion

但这不该挡住我们现在先把 `轨迹生成 + 多智能体交互` 做清楚。

## 现在最该推进的三步

1. 先把 Waymo 场景导出成可训练的 interaction samples。
2. 先做 learned target predictor / neighbor predictor 的最小版。
3. 再把 learned forecast 接回当前渲染链，替换 rule-based `hold / resume`。
