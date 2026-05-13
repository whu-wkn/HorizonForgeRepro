# CounterPhys 实施检查清单

## 快速开始指南

### 第一步：环境准备 (预计1天)
```bash
# 1. 检查依赖
python -c "import torch; print(torch.__version__)"  # 需要 >= 1.9
python -c "import open3d; print('Open3D OK')"  # 确保安装
python -c "import cv2; print('OpenCV OK')"  # 确保安装

# 2. 创建工作目录
mkdir -p work_dirs/implementation_phase1
mkdir -p work_dirs/implementation_phase2
mkdir -p work_dirs/implementation_phase3

# 3. 准备测试数据
# 确保有scene23的checkpoint和数据可用
ls work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth
```

### 第二步：模块1实施 - Mesh到Gaussian转换器 (预计3-5天)

#### 2.1 创建基础文件结构
```bash
# 创建模块目录
mkdir -p src/horizonforge_repro/hybrid
mkdir -p src/horizonforge_repro/hybrid/tests

# 创建核心文件
touch src/horizonforge_repro/hybrid/__init__.py
touch src/horizonforge_repro/hybrid/mesh_to_gaussian.py
touch src/horizonforge_repro/hybrid/gaussian_renderer.py
touch src/horizonforge_repro/hybrid/tests/test_converter.py
```

#### 2.2 实施检查点

**检查点1: 基础点云采样** (1天)
- [ ] 实现泊松磁盘采样
- [ ] 实现均匀采样
- [ ] 编写单元测试
- [ ] 验证采样质量

**检查点2: 高斯参数估计** (1天)
- [ ] 实现尺度估计
- [ ] 实现旋转四元数转换
- [ ] 实现球谐系数转换
- [ ] 验证参数合理性

**检查点3: 渲染管线** (1天)
- [ ] 实现基础Gaussian渲染
- [ ] 集成到OmniRe渲染器
- [ ] 测试渲染质量

**检查点4: 优化与测试** (1-2天)
- [ ] 性能优化
- [ ] 质量评估
- [ ] 编写文档

#### 2.3 验收测试
```bash
# 运行测试
python src/horizonforge_repro/hybrid/tests/test_converter.py

# 预期输出:
# ✓ 点云采样测试通过
# ✓ 高斯参数估计测试通过
# ✓ 渲染管线测试通过
# ✓ 整体质量评估通过
```

### 第三步：模块2实施 - 物理感知预测器 (预计5-7天)

#### 3.1 创建文件结构
```bash
mkdir -p src/horizonforge_repro/forecasting/physics_aware
mkdir -p src/horizonforge_repro/forecasting/physics_aware/tests

touch src/horizonforge_repro/forecasting/physics_aware/__init__.py
touch src/horizonforge_repro/forecasting/physics_aware/forecaster.py
touch src/horizonforge_repro/forecasting/physics_aware/agent_encoder.py
touch src/horizonforge_repro/forecasting/physics_aware/interaction_graph.py
touch src/horizonforge_repro/forecasting/physics_aware/physics_constraints.py
touch src/horizonforge_repro/forecasting/physics_aware/tests/test_forecaster.py
```

#### 3.2 实施检查点

**检查点1: 智能体编码器** (1天)
- [ ] 实现位置编码
- [ ] 实现速度编码
- [ ] 实现时序融合
- [ ] 单元测试

**检查点2: 交互图构建** (1天)
- [ ] 实现相对状态计算
- [ ] 实现边特征编码
- [ ] 实现图结构构建
- [ ] 可视化工具

**检查点3: 图神经网络** (1-2天)
- [ ] 实现图注意力层
- [ ] 实现消息传递
- [ ] 实现多层堆叠
- [ ] 性能测试

**检查点4: 轨迹解码器** (1天)
- [ ] 实现时序解码
- [ ] 实现多模态输出
- [ ] 条件控制支持

**检查点5: 物理约束层** (1天)
- [ ] 实现碰撞检测
- [ ] 实现车道约束
- [ ] 实现运动学约束
- [ ] 轨迹调整算法

**检查点6: 训练流程** (1-2天)
- [ ] 实现数据加载
- [ ] 实现损失函数
- [ ] 实现训练循环
- [ ] 实现验证评估

#### 3.3 验收测试
```bash
# 训练模型
bash scripts/train_physics_aware_forecaster.sh

# 预期输出:
# Epoch 1: train_loss=X.XX, val_loss=Y.YY
# Epoch 2: train_loss=X.XX, val_loss=Y.YY
# ...
# 最终验证: ADE < 2.0, FDE < 4.0
```

### 第四步：模块3实施 - 场景融合器 (预计3-5天)

#### 4.1 创建文件结构
```bash
mkdir -p src/horizonforge_repro/fusion
mkdir -p src/horizonforge_repro/fusion/tests

touch src/horizonforge_repro/fusion/__init__.py
touch src/horizonforge_repro/fusion/base_fusion.py
touch src/horizonforge_repro/fusion/color_matching.py
touch src/horizonforge_repro/fusion/lighting.py
touch src/horizonforge_repro/fusion/edge_blending.py
touch src/horizonforge_repro/fusion/shadows.py
touch src/horizonforge_repro/fusion/tests/test_fusion.py
```

#### 4.2 实施检查点

**检查点1: 颜色匹配** (1天)
- [ ] 实现直方图匹配
- [ ] 实现颜色迁移
- [ ] 实现场景自适应

**检查点2: 光照调整** (1天)
- [ ] 实现场景光照估计
- [ ] 实现亮度调整
- [ ] 实现对比度调整

**检查点3: 边缘融合** (1天)
- [ ] 实现边缘检测
- [ ] 实现alpha混合
- [ ] 实现多尺度融合

**检查点4: 阴影生成** (1天)
- [ ] 实现阴影方向计算
- [ ] 实现软阴影生成
- [ ] 实现阴影强度调整

**检查点5: 质量优化** (1天)
- [ ] 实现质量评估指标
- [ ] 实现参数调优
- [ ] 实现用户反馈

#### 4.3 验收测试
```bash
# 运行融合测试
python src/horizonforge_repro/fusion/tests/test_fusion.py

# 预期输出:
# ✓ 颜色匹配测试通过
# ✓ 光照调整测试通过
# ✓ 边缘融合测试通过
# ✓ 整体融合质量: PSNR > 28dB
```

### 第五步：模块4实施 - 评测系统 (预计2-3天)

#### 5.1 创建文件结构
```bash
mkdir -p src/horizonforge_repro/evaluation
mkdir -p src/horizonforge_repro/evaluation/metrics
mkdir -p src/horizonforge_repro/evaluation/benchmarks

touch src/horizonforge_repro/evaluation/__init__.py
touch src/horizonforge_repro/evaluation/metrics/trajectory.py
touch src/horizonforge_repro/evaluation/metrics/physics.py
touch src/horizonforge_repro/evaluation/metrics/visual.py
touch src/horizonforge_repro/evaluation/benchmarks/system_evaluator.py
```

#### 5.2 实施检查点

**检查点1: 轨迹评测** (1天)
- [ ] 实现ADE/FDE计算
- [ ] 实现碰撞率计算
- [ ] 实现车道遵守率计算

**检查点2: 物理评测** (1天)
- [ ] 实现接地一致性检查
- [ ] 实现深度排序检查
- [ ] 实现阴影一致性检查

**检查点3: 视觉评测** (1天)
- [ ] 实现PSNR/SSIM计算
- [ ] 实现FID计算
- [ ] 实现时序一致性检查

#### 5.3 验收测试
```bash
# 运行完整评测
bash scripts/run_full_evaluation.sh

# 预期输出包含:
# 轨迹预测: ADE=X.XX, FDE=Y.YY
# 物理合理性: grounding=X.XX, depth=X.XX
# 视觉质量: PSNR=X.XX, SSIM=X.XX
```

### 第六步：系统集成 (预计2-3天)

#### 6.1 集成检查点

**检查点1: 端到端流程** (1天)
- [ ] 实现完整pipeline
- [ ] 实现模块间接口
- [ ] 实现错误处理

**检查点2: 性能优化** (1天)
- [ ] 分析性能瓶颈
- [ ] 实现缓存机制
- [ ] 优化内存使用

**检查点3: 用户界面** (1天)
- [ ] 实现命令行接口
- [ ] 实现配置文件解析
- [ ] 实现结果可视化

#### 6.2 系统验收测试
```bash
# 运行端到端测试
bash scripts/test_end_to_end.sh

# 测试场景
# 1. 简单插入: 在空旷区域插入车辆
# 2. 复杂交互: 在交通流中插入车辆
# 3. 边界情况: 极端光照、天气等

# 预期: 所有测试通过，输出质量满足要求
```

---

## 每日工作流程建议

### 上午工作 (3小时)
1. **代码实现** (2小时)
   - 专注于当前模块的核心功能
   - 遵循TDD原则：先写测试再实现

2. **单元测试** (1小时)
   - 为新代码编写测试
   - 确保所有测试通过

### 下午工作 (3小时)
1. **集成测试** (1小时)
   - 测试模块间集成
   - 验证整体功能

2. **调试优化** (1.5小时)
   - 修复发现的问题
   - 优化性能瓶颈

3. **文档更新** (0.5小时)
   - 更新代码注释
   - 记录遇到的问题和解决方案

### 每周检查点

**周一**: 计划本周任务
- 确定要完成的检查点
- 评估技术风险

**周三**: 中期检查
- 检查进度是否正常
- 及时调整计划

**周五**: 周总结
- 验收本周成果
- 准备下周计划

---

## 问题排查指南

### 常见问题

#### 问题1: 内存不足
**症状**: CUDA out of memory
**解决方案**:
```python
# 减小batch size
config['batch_size'] = 16  # 从32减到16

# 启用梯度检查点
model.gradient_checkpointing_enable()

# 使用混合精度训练
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
```

#### 问题2: 训练不收敛
**症状**: loss不下降或NaN
**解决方案**:
```python
# 降低学习率
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)  # 从1e-4降低

# 添加梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 检查数据归一化
assert data.max() <= 1.0 and data.min() >= 0.0
```

#### 问题3: 渲染质量差
**症状**: 输出图像模糊或有伪影
**解决方案**:
```python
# 增加高斯数量
config['num_gaussians'] = 10000  # 从5000增加

# 调整渲染参数
config['render_threshold'] = 0.01  # 降低阈值
config['sh_degree'] = 3  # 增加球谐阶数
```

#### 问题4: 速度慢
**症状**: 处理时间过长
**解决方案**:
```python
# 启用CUDA
model.cuda()
data = data.cuda()

# 使用半精度
model.half()
data = data.half()

# 批量处理
for batch in dataloader:
    process_batch(batch)
```

---

## 代码模板

### 新模块模板
```python
"""
模块: [模块名称]
作者: [你的名字]
日期: [创建日期]

描述: [模块功能描述]
"""

import torch
import torch.nn as nn
from typing import Dict, Any

class NewModule(nn.Module):
    """
    [模块类描述]

    Args:
        config: 配置字典

    Examples:
        >>> model = NewModule(config)
        >>> output = model(input)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config

        # 在这里初始化模型组件
        self.layer1 = nn.Linear(config['input_dim'], config['hidden_dim'])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入张量

        Returns:
            输出张量
        """
        # 在这里实现前向传播逻辑
        return self.layer1(x)

def test_new_module():
    """测试函数"""
    # 准备测试数据
    config = {'input_dim': 10, 'hidden_dim': 20}
    model = NewModule(config)
    x = torch.randn(1, 10)

    # 测试前向传播
    output = model(x)
    assert output.shape == (1, 20)

    print("✓ NewModule测试通过")

if __name__ == "__main__":
    test_new_module()
```

### 测试模板
```python
"""
[模块名称] 测试
"""

import unittest
import torch
import numpy as np

class TestNewModule(unittest.TestCase):
    """测试新模块"""

    def setUp(self):
        """测试前准备"""
        self.config = {'input_dim': 10, 'hidden_dim': 20}
        self.model = NewModule(self.config)

    def test_forward_pass(self):
        """测试前向传播"""
        x = torch.randn(1, 10)
        output = self.model(x)
        self.assertEqual(output.shape, (1, 20))

    def test_gradient_flow(self):
        """测试梯度流"""
        x = torch.randn(1, 10, requires_grad=True)
        output = self.model(x)
        loss = output.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_edge_cases(self):
        """测试边界情况"""
        # 测试空输入
        with self.assertRaises(Exception):
            self.model(torch.randn(0, 10))

        # 测试超大输入
        large_input = torch.randn(1, 1000)
        with self.assertRaises(Exception):
            self.model(large_input)

if __name__ == '__main__':
    unittest.main()
```

---

## 进度跟踪表

### 模块完成度跟踪

| 模块 | 检查点1 | 检查点2 | 检查点3 | 检查点4 | 检查点5 | 检查点6 | 整体进度 |
|------|---------|---------|---------|---------|---------|---------|----------|
| Mesh到Gaussian | □ | □ | □ | □ | - | - | 0% |
| 物理感知预测器 | □ | □ | □ | □ | □ | □ | 0% |
| 场景融合器 | □ | □ | □ | □ | □ | - | 0% |
| 评测系统 | □ | □ | □ | - | - | - | 0% |
| 系统集成 | □ | □ | □ | - | - | - | 0% |

### 每周进度记录

**Week 1**: __________
**Week 2**: __________
**Week 3**: __________
**Week 4**: __________
**Week 5**: __________
**Week 6**: __________
**Week 7**: __________
**Week 8**: __________

---

## 成功标准

### 最小可行产品 (MVP)
- [ ] 能处理稀疏控制点输入
- [ ] 能预测合理的车辆响应
- [ ] 能生成物理合理的场景
- [ ] 能渲染出可接受的视频

### 发布版本
- [ ] 所有核心功能实现
- [ ] 通过所有验收测试
- [ ] 性能达到预定指标
- [ ] 文档完整

### 优秀版本
- [ ] 超越所有性能指标
- [ ] 支持语言输入
- [ ] 实现实时交互
- [ ] 开源发布

---

## 资源和支持

### 参考资源
- **PyTorch文档**: https://pytorch.org/docs/
- **3D Gaussian Splatting论文**: https://repo.samuelessere.com/Overview/3DGS/3D_Gaussian_Splatting.pdf
- **图神经网络教程**: https://distill.pub/2021/gnn-intro/

### 获取帮助
1. 查看技术文档 `TECHNICAL_IMPLEMENTATION_PLAN.md`
2. 检查错误日志
3. 运行单元测试定位问题
4. 参考代码模板和示例

---

这份检查清单提供了详细的实施步骤和验收标准。按照这个清单执行，可以确保项目的有序推进和高质量完成。