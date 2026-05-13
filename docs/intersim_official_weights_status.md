# InterSim 官方权重排查记录

## 当前结论

当前本机还没有拿到官方 InterSim / M2I 预训练模型权重。

我已经尝试用 `gdown` 拉两个官方 README 里的 Google Drive 文件夹：

- InterSim 默认 relation predictor：
  `https://drive.google.com/drive/folders/1oDkIcttHwcaFSir1L02tp2U8mX20NEk1?usp=sharing`
- M2I relation predictor README：
  `https://drive.google.com/drive/folders/1QDWprt5osGimSlfqYZj1rqzr2HzCyeIs`

结果：

- 第一个链接会跳转到 Google 登录页，匿名访问无法列目录。
- 第二个链接当前返回 404，匿名访问无法列目录。
- 本地 `gdown --folder` 和 `gdown --folder --no-cookies --id` 都失败。

日志位置：

- `/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/download_logs/intersim_default_gdown.log`
- `/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/download_logs/intersim_default_id_nocookies_gdown.log`
- `/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/download_logs/m2i_relation_gdown.log`
- `/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/download_logs/m2i_relation_id_nocookies_gdown.log`

## 官方配置期望的权重路径

InterSim 配置文件：

`/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/simulator/config.py`

里面的 `model_path` 指向这些文件：

```text
prediction/M2I/guilded_m_pred/pretrained/LowSpeedGoalDn.model.30.bin
prediction/M2I/marginal_prediction/pretrained/8S.raster.maskNonInfFilterSteadyP5.Loopx10.0410.model.9.bin
prediction/M2I/relation_predictor/pretrained/infPred.NoTail.timeOffset.loopx2.IA.v2x.NonStop20.noIntention.0424.model.60.bin
prediction/M2I/variety_loss_prediction/pretrained/model.26.bin
prediction/M2I/marginal_prediction_tnt/pretrained/tnt.model.21.bin
```

默认 InterSim simulation 最关键的是 relation predictor：

```text
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/simulator/prediction/M2I/relation_predictor/pretrained/infPred.NoTail.timeOffset.loopx2.IA.v2x.NonStop20.noIntention.0424.model.60.bin
```

## 本地已有但不是官方模型权重的文件

仓库里目前只有：

```text
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/simulator/pred_relations.dict.eval.model.14.bin.2021-07-15-04-15-32
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/p4p/womd_relations/gt_relations/gt_direct_relation_WOMD_validation_interactive.pickle
```

前者是一个 relation prediction 结果字典，大小约 1.2MB，不是可加载的神经网络 `.bin` 权重。

## 手动下载建议

如果你能用浏览器登录 Google 账号打开 Drive 链接，优先下载 InterSim 默认 relation predictor 文件夹里的模型文件，然后放到：

```text
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/simulator/prediction/M2I/relation_predictor/pretrained/
```

最关键的文件名应为：

```text
infPred.NoTail.timeOffset.loopx2.IA.v2x.NonStop20.noIntention.0424.model.60.bin
```

如果 Drive 里文件名不完全一致，也先下载下来放到：

```text
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/InterSim/pretrained_downloads/manual/
```

我后续可以根据实际文件名和 `torch.load` 内容判断如何接到 InterSim 配置里。

## 检查命令

下载后运行：

```bash
/home/lizhicheng/wkn/HorizonForgeRepro/scripts/check_intersim_official_weights.sh
```

如果 required 权重显示 `OK`，再继续做官方 InterSim / M2I predictor 适配。

## 其他已有模型排查：ProSim

InterSim / M2I 官方权重暂时被 Google Drive 权限挡住后，我继续检查了 ProSim。

ProSim 官方 README 明确提供了一个 demo checkpoint：

```text
https://drive.google.com/file/d/1d_SyBGC8Ru-8Iw8c_JKvJ7PXZ96kGm7F/view?usp=sharing
```

当前已经成功下载到：

```text
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/ProSim/prosim_demo/ckpt/prosim_demo_model.ckpt
```

基本检查结果：

```text
size: 294,501,385 bytes
torch.load: OK
checkpoint type: dict
epoch: 5
global_step: 153195
state_dict keys: 1478
```

ProSim mini dataset 也已经下载：

```text
/home/lizhicheng/wkn/HorizonForgeRepro/third_party/ProSim/prosim_demo/data/prosim_instruct_mini.zip
```

但这个 mini zip 只包含 ProSim-Instruct 的 text / tag prompts，不包含完整 `trajdata_cache` 或 Waymo motion cache。

当前运行 ProSim 官方 demo 的额外缺口：

```text
environment:
- /home/lizhicheng/miniconda3/envs/uniscene_118
- ProSim import: OK
- checkpoint load_from_checkpoint: OK
- loaded model parameters: 11,399,220

missing data:
- ProSim / trajdata 处理后的 Waymo cache
- 如果跑 text prompting，还需要 Llama3-8B-Instruct 本地模型
```

我在 `uniscene_118` 里补过这些包：

```text
yacs
intervaltree
simplification
trajdata from Ariostgx/trajdata@80c79e23cfddb10074e1d1a0442451614d40913f
peft==0.7.1
transformers==4.37.2
```

注意：`trajdata` 安装过程一度把 `numpy / scipy / matplotlib` 升级到和 Waymo 包冲突的版本，我已经把核心版本回退到：

```text
numpy==1.24.4
scipy==1.9.1
matplotlib==3.6.1
```

所以当前模型选择状态是：

- InterSim 官方模型：任务最贴近 “给定一辆车新轨迹，其他车响应”，但官方权重链接当前需要登录/不可匿名下载。
- ProSim demo 模型：权重已经拿到，任务是 promptable closed-loop traffic simulation，更偏语言/闭环多车仿真；下一步需要补依赖和数据 cache 才能实际跑官方 demo。
- 本地 Wayformer：已经能训练和渲染，但它仍是我们自训 baseline，不是成熟公开权重。
