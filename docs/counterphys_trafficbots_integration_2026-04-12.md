# CounterPhys TrafficBots Integration (2026-04-12)

## 结论

当前 repo 已经把 `TrafficBotsV1.5` 主干接到了 CounterPhys 的 scene-level 样本上，并且在本机上跑通了：

- CPU smoke fit：`1` batch 成功结束
- GPU short fit：`10` batches 成功结束

可直接复现的启动脚本：

- [run_counterphys_trafficbots_smoke.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_counterphys_trafficbots_smoke.sh)

## 本地 Waymo 数据现状

本机可见的 Waymo 原始数据主要在：

- `/home/lizhicheng/wkn/waymo/train`
- `/home/lizhicheng/wkn/waymo/valid`

文件名是：

- `segment-..._with_camera_labels.tfrecord`

这类文件是 Waymo 感知/传感器数据风格，不是 `TrafficBotsV1.5/scripts/pack_h5_womd.py` 直接要求的 WOMD `Scenario` tfrecord。

因此这轮没有直接走官方 `Scenario -> h5` 打包链，而是采用：

- `CounterPhys samples.json -> TrafficBots custom datamodule`

## 新增接入层

新增文件：

- [data_counterphys_json.py](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/src/data_modules/data_counterphys_json.py)
- [counterphys_json.yaml](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/configs/datamodule/counterphys_json.yaml)
- [empty.yaml](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/configs/callbacks/empty.yaml)
- [empty.yaml](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/configs/loggers/empty.yaml)

数据源默认使用：

- `/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_interactions_scene23_798_v1/samples.json`

当前做法：

- 直接读取 CounterPhys 的 target+neighbors 轨迹窗口
- 组装成 TrafficBots 原始 datamodule 所需张量键
- 用 target-centric local 坐标作为 scene 坐标
- 用轻量 dummy map / dummy traffic light 占位，先跑通主干训练

## 对主干做的兼容修改

修改文件：

- [run.py](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/src/run.py)
- [waymo_motion.py](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/src/pl_modules/waymo_motion.py)
- [navigation.py](/home/lizhicheng/wkn/HorizonForgeRepro/third_party/TrafficBotsV1.5/src/models/navigation.py)

主要改动：

- 兼容本机现有 `pytorch-lightning` 新版本
- 去掉训练 smoke 对 `waymo_open_dataset` 的硬依赖
- 补上 `navi_mode=dummy` 的缺失分支
- 修正单卡时不该误进 DDP

## 当前可用环境

这轮没有继续卡在官方老 conda 环境上，而是直接用了 repo 内轻量 venv：

- `/home/lizhicheng/wkn/HorizonForgeRepro/.venv_trafficbots_base`

它复用本机已有 torch/lightning，只额外补了：

- `transforms3d`

## 已验证产物

CPU smoke：

- [epoch=0-step=1.ckpt](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/trafficbots_counterphys_base_smoke/checkpoints/epoch=0-step=1.ckpt)

GPU short run：

- [epoch=0-step=10.ckpt](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/trafficbots_counterphys_gpu_short/checkpoints/epoch=0-step=10.ckpt)

脚本 smoke：

- [epoch=0-step=1.ckpt](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/trafficbots_counterphys_script_smoke/checkpoints/epoch=0-step=1.ckpt)

## 还没做的事

- 还没有把 `TrafficBots` 输出重新接回 CounterPhys `forecast.json` schema
- 还没有做 target-controlled rollout / target clamping
- 还没有接官方 WOMD `Scenario` 数据
- 还没有做正式 validation metrics，因为本机当前没有 `waymo_open_dataset` API 链

## 下一步建议

1. 训练一版更长的单卡 checkpoint，例如 `1-3` epochs / `100-500` batches
2. 新增 `apply_counterphys_trafficbots.py`，把主干 rollout 接回 CounterPhys forecast/rendering
3. 如果用户能提供真正的 WOMD motion `Scenario` 路径，再把 datamodule 切到官方 packer / h5 链
