# Installation (Open-Source Modules)

这些模块依赖较重且可能有冲突，建议你为每个第三方仓库准备独立 Conda 环境。

## 1. DriveStudio / OmniRe（Gaussian 渲染核心）

参考 `third_party/drivestudio/README.md`：

```bash
git clone --recursive https://github.com/ziyc/drivestudio.git
cd drivestudio

conda create -n drivestudio python=3.9 -y
conda activate drivestudio
pip install -r requirements.txt
pip install git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0
pip install git+https://github.com/facebookresearch/pytorch3d.git
pip install git+https://github.com/NVlabs/nvdiffrast

cd third_party/smplx/
pip install -e .
cd ../..
```

## 2. pix2gestalt（Amodal inpainting）

参考 `third_party/pix2gestalt/README.md`：

```bash
conda create -n pix2gestalt python=3.9
conda activate pix2gestalt
cd pix2gestalt
pip install -r requirements.txt
git clone https://github.com/CompVis/taming-transformers.git
pip install -e taming-transformers/
git clone https://github.com/openai/CLIP.git
pip install -e CLIP/
```

另外需要下载：
- pix2gestalt ckpt
- SAM ckpt（`sam_vit_b/h/l.pth`）

## 3. Difix3D+

参考 `third_party/difix3d/README.md`：

```bash
cd difix3d
pip install -r requirements.txt
```

## 4. TrajectoryCrafter

参考 `third_party/trajectorycrafter/README.md`：

```bash
conda create -n trajcrafter python=3.10
conda activate trajcrafter
pip install -r requirements.txt
```

并下载预训练模型（仓库提供了 `download/download_hf.sh`）。

仓库里另外补了一个直接接当前 `OmniRe mesh replacement` 结果的 smoke 入口：

```bash
bash scripts/run_trajectorycrafter_smoke_mesh_replace_i1_v1.sh
```

如果你不想把大模型下载和推理绑在前台终端上，可以用后台 launcher：

```bash
bash scripts/start_trajectorycrafter_smoke_mesh_replace_i1_v1.sh
bash scripts/check_trajectorycrafter_smoke_mesh_replace_i1_v1.sh
```

当前这组脚本默认输入是：

- `work_dirs/official_omnire/scene23_full_30k_v2/mesh_replace_i1_v1/replaced.mp4`

状态脚本会同时汇报：

- 后台 PID
- 输出目录文件数
- HuggingFace cache 大小
- 最新 `.incomplete` blob 的大小与修改时间
- 最新 `xet` 下载日志尾部
