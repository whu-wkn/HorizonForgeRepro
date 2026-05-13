# CounterPhys 第 5 步：Sparse-Control Forecasting 原型

## 目标

这一步的目标不是直接做最终轨迹预测模型，而是先把 CounterPhys 第一版任务里最关键的接口跑通：

- 输入不是完整未来轨迹
- 只给插入车的稀疏控制
- 系统自动补全插入车的完整未来轨迹
- 同时预测附近若干邻车的响应式未来轨迹

这样后面才能把 `forecasting + physics-aware insertion` 串成一条完整链路。

## 当前任务设定

第一版 prototype 固定为：

- 场景：`scene23_full_30k_v2`
- 任务：`vehicle insertion`
- 控制形式：`sparse control points`
- 预测范围：插入车 + 最近 `K=5` 辆邻车

当前协议文件：

- [counterphys_scene23_insertion_sparse_control.json](/home/lizhicheng/wkn/HorizonForgeRepro/examples/counterphys_scene23_insertion_sparse_control.json)

## 输入

当前原型输入包括：

1. `scene_ckpt`
   已训练好的 OmniRe 场景 checkpoint

2. `anchor_instance_id`
   用来定义插入车初始参考坐标系的锚点车辆

3. `sparse_control_points`
   插入车的稀疏未来控制点，使用局部坐标定义

4. `neighbor_top_k`
   需要预测响应的邻车数量

5. `interaction_radius_m`
   判断是否需要让邻车减速避让的交互半径

## 当前实现

当前入口：

- [forecast_counterphys_sparse_control.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/forecast_counterphys_sparse_control.py)
- [run_counterphys_forecast_scene23_insertion.sh](/home/lizhicheng/wkn/HorizonForgeRepro/scripts/run_counterphys_forecast_scene23_insertion.sh)

当前实现逻辑是一个可运行的 rule-based prototype：

1. 用稀疏控制点线性插值出插入车的 dense future trajectory
2. 将局部轨迹转换到世界坐标
3. 从轨迹切线估计目标车 yaw 和速度
4. 选取离目标轨迹最近的 `top-k` 邻车
5. 对交互风险较高的邻车施加 `yield_slowdown`
6. 输出目标车和邻车的完整预测结果

## 输出

当前输出目录：

- [counterphys_forecast_scene23_insertion_v1](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_forecast_scene23_insertion_v1)

当前落盘文件：

- [forecast.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_forecast_scene23_insertion_v1/forecast.json)
- [summary.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_forecast_scene23_insertion_v1/summary.json)
- [trajectory_preview.png](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_forecast_scene23_insertion_v1/trajectory_preview.png)

### `forecast.json`

包含：

- target agent 完整未来轨迹
- neighbor agents 响应式未来轨迹
- scene / protocol / frame metadata

其中 `target_agent` 当前包含：

- `local_offsets_xyz`
- `world_positions_xyz`
- `yaw_deg`
- `speed_mps`

其中 `neighbors` 当前包含：

- `instance_id`
- `response_mode`
- `min_distance_m`
- `original_positions_xyz`
- `predicted_positions_xyz`
- `scale_profile`

### `summary.json`

当前 summary 记录：

- 邻车 id 列表
- 邻车数量
- interaction radius
- max slowdown

### `trajectory_preview.png`

当前 preview 为一个简单 BEV 可视化：

- 蓝色：插入车目标轨迹
- 灰色：邻车原始轨迹
- 红色：邻车预测轨迹

## 当前 scene23 运行结果

本次运行关键结果：

- target frames：`60`
- 邻车数量：`5`
- 邻车 ids：`[3, 2, 1, 5, 6]`
- 发生显式响应的邻车：`instance 3`
- `instance 3` 当前 response mode：`yield_slowdown`
- 其余邻车当前 response mode：`keep`

本次 target 轨迹起终点世界坐标：

- first: `[18.9323, 0.3358, 0.9679]`
- last: `[20.4572, -6.8798, 0.9311]`

## 这一步的意义

这一步说明 CounterPhys 的任务接口已经不再停留在文档层，而是已经具备：

- partial control 输入
- target future 补全
- neighbor response 预测
- 标准化 JSON 输出
- 可视化预览

后续只需要把这份 `forecast.json` 接到当前的 mesh insertion 渲染链里，就可以得到：

`partial control -> forecast -> physics-aware insertion -> edited video`

## 当前局限

当前 prototype 仍然只是第一版：

- 邻车响应是 rule-based，不是 learned predictor
- 只预测 top-k 邻车，不是全场景
- 目前只支持 insertion 任务
- 还没有直接驱动视频渲染

## 下一步

下一步固定为：

1. 读取 `forecast.json`
2. 将 target forecast 直接转成插入车逐帧 pose
3. 将 neighbor predicted trajectories 接回动态车辆轨迹
4. 输出第一版 `forecast-conditioned insertion video`
