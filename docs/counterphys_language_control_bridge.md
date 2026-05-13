# CounterPhys 语言控制桥接层

## 当前结论

截至 `2026-04-05`，本地和官方 `LangTraj` 仓库都只有文档，没有可直接运行的 inference / training 代码：

- 本地仓库：`third_party/langtraj`
- 官方项目页：`https://langtraj.github.io/`
- 官方 GitHub：`https://github.com/jxmmy7777/langtraj`

因此，CounterPhys 不能把 `LangTraj` 当作现成可接入模块。更现实的做法是先把接口层搭起来，后面再替换为真实训练好的语言轨迹模型。

## 桥接层目标

第一版桥接层只做一件事：

`自然语言意图 -> CounterPhys sparse-control protocol JSON`

这样后续无论接：

- 官方 LangTraj inference
- 自己训练的 language-to-trajectory 模型
- 规则 / LLM / retrieval 版本

都只需要产出同一种协议格式。

## 当前实现

实现脚本：

- `src/horizonforge_repro/run/lang_to_counterphys_sparse_control.py`

一键入口：

- `scripts/run_counterphys_from_text_scene23.sh`

输入：

- 一句中文或英文指令

输出：

- `protocol.json`

该 `protocol.json` 兼容现有：

- `forecast_counterphys_sparse_control.py`
- `render_omnire_mesh_replacement.py`

## 当前支持的语言槽位

第一版只覆盖最小 MVP：

- 车辆类型：`sedan / suv / truck / sports car / bus`
- 颜色：`white / black / silver / red / blue / yellow / green / pink`
- 动作：`直行 / 左变道 / 右变道 / 左转 / 右转`
- 速度：`加速 / 减速 / 保持`

这不是最终模型，只是接口层原型。

## 为什么这一步必要

论文主线要做的是：

`语言意图 -> 目标车轨迹提议 -> 交互式邻车响应 -> 物理合理视频编辑`

如果没有统一协议层，后面一旦：

- 换模型
- 换训练方式
- 换 prompt 形式

整条编辑链都会被迫重写。

## 下一步

1. 用这个桥接层先跑通 `text -> forecast -> render` 闭环。
2. 再把规则解析器替换成真正的 `language-conditioned target proposal` 模型。
3. 重点研发 `interaction-aware response forecasting`，这是 CounterPhys 真正的论文贡献点。
