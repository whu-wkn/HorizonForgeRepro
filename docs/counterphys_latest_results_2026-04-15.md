# CounterPhys 最新结果简表

日期：2026-04-15

## 1. 当前最强 predictor 结果

实验：
- full WOMD `v4 strict-unaffected + changed_weight=4`
- 原始 full run 目录：[counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun)
- 续训目录：
  - [finetune_v1_fast_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v1_fast_debug)
  - [finetune_v2_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v2_debug)
  - [finetune_v5_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v5_debug)
  - [finetune_v4_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v4_debug)
  - [finetune_v6_debug](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_finetune_v6_debug)

最终结果：
- overall：
  - `ADE/FDE = 0.803 / 2.095`
  - `CV = 1.010 / 2.731`
- affected：
  - `ADE/FDE = 1.063 / 2.446`
  - `CV = 1.307 / 3.154`
- changed：
  - `ADE/FDE = 1.064 / 2.447`
  - `CV = 1.309 / 3.159`
- unchanged：
  - `ADE/FDE = 0.796 / 2.086`
  - `CV = 1.002 / 2.720`

结论：
- 当前 full predictor 已经在四组指标上全部优于 CV
- 在低学习率续训到第 12 个 epoch 后，结果仍在稳定变好，只是提升已经开始变小
- 这是目前最强、也最值得汇报的主结果

## 2. 2048 子集上的 gating 结果

实验：
- predictor: [counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4)
- selector: [counterphys_affected_agent_selector_womd_2048_v4_grouped](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_affected_agent_selector_womd_2048_v4_grouped)

selector 最好结果：
- `precision = 0.462`
- `recall = 0.900`
- `F1 = 0.610`
- heuristic `F1 = 0.110`

learned gate 固定阈值 `0.5`：
- 文件：[learned_gate_metrics_epoch04_selector05.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4/learned_gate_metrics_epoch04_selector05.json)
- overall：
  - `ADE/FDE = 0.978 / 2.637`
  - `CV = 0.985 / 2.658`
- affected：
  - `ADE/FDE = 1.049 / 2.078`
  - `CV = 1.118 / 2.313`

阈值 sweep：
- 文件：[learned_gate_sweep_epoch04_selector05.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_2048_grouped_v4_strict_unaffected_w4/learned_gate_sweep_epoch04_selector05.json)

两个推荐 operating point：
- `t = 0.05`：
  - overall 最优
  - `ADE/FDE = 0.974 / 2.601`
- `t = 0.9`：
  - affected 更强
  - affected `ADE/FDE = 1.030 / 2.048`

结论：
- 在小口径 / 稀疏监督 regime 下，selector + gating 是有价值的
- 这条线已经构成一个可讲的系统结果

## 3. full 口径上的 gating 结论

实验：
- full selector 当前输出：[counterphys_affected_agent_selector_womd_full_v4_grouped](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_affected_agent_selector_womd_full_v4_grouped)
- full hard gate 结果：[learned_gate_metrics_epoch04_selector01_t050.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun/learned_gate_metrics_epoch04_selector01_t050.json)
- full sweep 结果：[learned_gate_sweep_epoch04_selector01.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun/learned_gate_sweep_epoch04_selector01.json)
- full soft gate 结果：[soft_gate_metrics_epoch04_selector01_pow1.json](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/counterphys_joint_scene_model_womd_pseudo_gt_v4_strict_unaffected_w4_fullrun/soft_gate_metrics_epoch04_selector01_pow1.json)

结论：
- full 口径上，hard gate 和 soft gate 都仍然优于 CV
- 但都不如 raw predictor
- 这说明随着数据规模提升，predictor 本身已经足够强，gating 更适合作为：
  - 小数据 regime 的稳健模块
  - 可选 operating mode
  - 而不是 full 口径下的固定默认路径

## 4. 当前最稳的汇报口径

一句话：

**当前最强结果来自 full predictor；当前最有方法味道的结果来自小口径上的 selector + gating；两者合起来说明这条 sparse-intervention pseudo-GT supervision 路线是成立的。**

## 5. TrafficBots Rollout Bank 接入进展

这一步已经从“想法”推进到“真实可运行”。

新增脚本：
- [export_counterphys_trafficbots_rollout_bank.py](/home/lizhicheng/wkn/HorizonForgeRepro/src/horizonforge_repro/run/export_counterphys_trafficbots_rollout_bank.py)

它现在能做：
- 读取 `CounterPhys intervention jsonl`
- 加载 `TrafficBots` checkpoint
- 对目标车施加 `dense target future` teacher-forcing override
- 输出可直接喂给 pseudo-GT builder 的 `rollout bank jsonl`

当前 smoke backbone：
- checkpoint: [epoch=0-step=200.ckpt](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/trafficbots_official_womd_h5_short_v2/checkpoints/epoch=0-step=200.ckpt)

### 5.1 单条样本 smoke

产物：
- rollout bank: [samples_speedup_smoke.jsonl](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/tmp_trafficbots_rollout_bank_smoke/samples_speedup_smoke.jsonl)
- pseudo-GT 回灌结果: [samples_speedup_smoke_pseudogt.jsonl](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/tmp_trafficbots_rollout_bank_smoke/samples_speedup_smoke_pseudogt.jsonl)

结论：
- `TrafficBots controlled rollout -> rollout bank -> pseudo-GT builder` 这条链已经跑通
- 当前 short checkpoint 下，候选已经能被 scorer 消费，但单条样本里被选中的仍然是规则候选，不是 `trafficbots_joint_*`

### 5.2 16 条 `speed_up_1p2` 小批量结果

产物：
- `k=4` rollout bank: [samples_speedup16_rollout_bank.jsonl](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/tmp_trafficbots_rollout_bank_smoke/samples_speedup16_rollout_bank.jsonl)
- `k=4` pseudo-GT: [samples_speedup16_pseudogt.jsonl](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/tmp_trafficbots_rollout_bank_smoke/samples_speedup16_pseudogt.jsonl)
- `k=8` rollout bank: [samples_speedup16_rollout_bank_k8.jsonl](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/tmp_trafficbots_rollout_bank_smoke/samples_speedup16_rollout_bank_k8.jsonl)
- `k=8` pseudo-GT: [samples_speedup16_pseudogt_k8.jsonl](/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/tmp_trafficbots_rollout_bank_smoke/samples_speedup16_pseudogt_k8.jsonl)

统计：
- `16` 条 intervention
- `114` 个 candidate agents
- `13` 个 pseudo-affected

选择结果：
- `k=4`：只选中了 `1/114` 个 `trafficbots_joint_*`
- `k=8`：仍然只选中了 `1/114` 个 `trafficbots_joint_*`

结论：
- rollout bank 接口已经不是阻塞项
- 当前 `short_v2` checkpoint 的 controlled rollout 候选还偏弱
- 增加 joint future 数量从 `4 -> 8` 没带来实质改善
- 所以下一步不该再纠缠 rollout 数，而应该优先把 `TrafficBots` backbone 继续训强，再替换规则 bank
