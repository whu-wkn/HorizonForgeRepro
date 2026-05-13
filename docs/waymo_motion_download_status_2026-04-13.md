# Waymo Motion Download Status (2026-04-13)

## 本地已有数据

已确认本地旧目录：

- `/home/lizhicheng/wkn/waymo/train`
- `/home/lizhicheng/wkn/waymo/valid`

内容是：

- `segment-..._with_camera_labels.tfrecord`

这不是 `TrafficBotsV1.5` 官方 `pack_h5_womd.py` 直接需要的 WOMD `Scenario` motion 数据。

## 已启动的官方下载

下载源：

- `gs://waymo_open_dataset_motion_v_1_2_0/uncompressed/scenario/`

本地落盘目录：

- `/home/lizhicheng/wkn/waymo_motion_v_1_2_0/uncompressed/scenario`

下载内容：

- `training`
- `validation`
- `testing`

## 当前状态

下载已正常开始，说明：

- `gcloud` 已登录
- `gsutil` 可访问 Waymo 官方 bucket
- 本机磁盘空间充足

## 后续入口

下载完成后，使用：

- [run_trafficbots_pack_womd_v120.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_trafficbots_pack_womd_v120.sh)

将官方 `Scenario` 数据打包成：

- `training.h5`
- `validation.h5`
- `testing.h5`
- `val_scenarios/*.pickle`
