# CounterPhys 第 6 步：Forecast-Conditioned Insertion Rendering

## 目标

这一步的目标是把第 5 步导出的 `forecast.json` 真正接入当前可运行的 mesh insertion 渲染链，得到第一版：

- 插入车不再依赖手工完整轨迹
- 插入车直接跟随 forecasting 输出的 target future
- 周围车辆可以根据 forecasting 输出的 neighbor response 进行响应式渲染

也就是把链路真正打通为：

`partial control -> forecast -> physics-aware insertion -> edited video`

## 当前入口

渲染脚本：

- [render_omnire_mesh_replacement.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/render_omnire_mesh_replacement.py)

新增运行入口：

- [run_counterphys_render_scene23_insertion.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_counterphys_render_scene23_insertion.sh)

## 这一步新增的能力

当前渲染器已经支持：

1. 读取 `forecast.json`
2. 用 `target_agent.world_positions_xyz` 作为插入车逐帧世界坐标
3. 用 `target_agent.yaw_deg` 作为插入车逐帧朝向
4. 用 `neighbors[*].predicted_positions_xyz` 临时覆盖场景中邻车位置
5. 保持左侧 `original.mp4` 为未编辑原场景
6. 右侧 `inserted.mp4` 为 `neighbor forecast + inserted mesh` 的编辑结果

## 当前结果

当前输出目录：

- [counterphys_forecast_insert_v1](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1)

主要文件：

- [compare.mp4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/compare.mp4)
- [inserted.mp4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/inserted.mp4)
- [original.mp4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/original.mp4)
- [mesh_only.mp4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/mesh_only.mp4)
- [manifest.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/manifest.json)

首帧中间图：

- [original_000.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/debug_frames/original_000.png)
- [background_000.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/debug_frames/background_000.png)
- [mesh_000.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/debug_frames/mesh_000.png)
- [composite_000.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/debug_frames/composite_000.png)

## 运行配置

当前使用：

- scene ckpt:
  [checkpoint_final.pth](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth)
- mesh asset:
  [instance144_highres_sam_texgen.glb](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/hunyuan_instance144_highres_sam_texgen_v1/instance144_highres_sam_texgen.glb)
- forecast input:
  [forecast.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_forecast_scene23_insertion_v1/forecast.json)

当前视频参数：

- `60` 帧
- `24 FPS`
- `1920 x 640`
- 总时长 `2.5s`

## 当前 sanity check

从 [manifest.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/counterphys_forecast_insert_v1/manifest.json) 可以确认：

- `forecast_json` 已接入
- `forecast_neighbors_applied = true`
- `first_render_debug.used_forecast_target = true`

当前应用到场景中的邻车 forecast summary 为：

- instance `3`: `yield_slowdown`
- instance `2`: `keep`
- instance `1`: `keep`
- instance `5`: `keep`
- instance `6`: `keep`

## 这一步的意义

这一步标志着 CounterPhys 不再只是：

- 有任务定义
- 有 forecasting JSON
- 有可运行的 insertion baseline

而是已经首次形成了完整可运行闭环：

- sparse control
- target completion
- neighbor response
- edited scene rendering
- output video

## 当前局限

当前这一步仍然是第一版 prototype：

- 邻车响应目前只是位置 override，没有显式更新朝向
- 邻车响应只对 top-k 局部邻车生效
- 当前 still relies on rule-based forecasting，不是 learned predictor
- 还没有额外导出 “edited background only” 视频，当前主要看 compare / inserted

## 下一步

下一步建议固定为：

1. 给 neighbor response 补 orientation update
2. 导出 `edited_background.mp4`
3. 建立第一版 `oracle vs partial-control` 对比
4. 再进入 benchmark 子集整理
