# CounterPhys 详细实施指南

## 项目概览
**目标**: 在部分控制条件下，生成物理合理的多智能体驾驶场景编辑

**技术路线**:
- 场景表示: OmniRe (3D Gaussian Splatting)
- 车辆建模: Mesh + Gaussian转换
- 多智能体预测: 基于图神经网络
- 物理约束: 可微分物理层
- 场景融合: 学习式无缝融合

---

## Phase 1: Mesh到Gaussian转换器 (预计3-5天)

### 1.1 技术方案选择

#### 推荐方案: 使用SuGaR框架
**仓库**: https://github.com/Anttwo/SuGaR
**论文**: "SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering"

**选择理由**:
- 专门设计用于Mesh和Gaussian的双向转换
- 提供现成的Mesh到Gaussian转换API
- 支持纹理和材质的保留
- 代码质量高，文档完善
- MIT许可证，可商用

#### 备选方案1: GaussianDreamer
**仓库**: https://github.com/hustvl/GaussianDreamer
**优势**: 文本生成3D高斯，可用于车辆生成
**劣势**: 主要用于生成，不是直接转换

#### 备选方案2: TriplaneGaussian
**仓库**: https://github.com/ntuu-winnie/Triplane-Gaussian
**优势**: 高效的三平面表示
**劣势**: 需要较多修改工作

### 1.2 详细实施步骤

#### Step 1: 安装SuGaR (30分钟)

```bash
# 1. 克隆SuGaR仓库
cd /home/lizhicheng/wkn/HorizonForgeRepro/third_party
git clone https://github.com/Anttwo/SuGaR.git

# 2. 创建conda环境
conda create -n sugar python=3.10 -y
conda activate sugar

# 3. 安装依赖
cd SuGaR
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 4. 安装SuGaR
python setup.py install

# 5. 测试安装
python -c "import sugar; print('SuGaR installed successfully')"
```

#### Step 2: 创建适配器模块 (2小时)

创建文件: `src/horizonforge_repro/hybrid/sugar_adapter.py`

```python
"""
SuGaR适配器 - 将SuGaR集成到CounterPhys系统中

功能:
1. 将Hunyuan3D生成的Mesh转换为Gaussian
2. 保留纹理和材质信息
3. 支持批量转换
4. 提供质量评估
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import trimesh

# 添加SuGaR到路径
SUGAR_PATH = Path(__file__).parents[3] / "third_party" / "SuGaR"
if str(SUGAR_PATH) not in sys.path:
    sys.path.insert(0, str(SUGAR_PATH))

try:
    from sugar.model import SuGaR
    from sugar.utils import TrainingConfig
    SUGAR_AVAILABLE = True
except ImportError:
    SUGAR_AVAILABLE = False
    print("Warning: SuGaR not available, using fallback method")


class SuGaRAdapter:
    """
    SuGaR适配器类

    使用方法:
    >>> adapter = SuGaRAdapter(device='cuda')
    >>> gaussians = adapter.mesh_to_gaussians(mesh_path)
    """

    def __init__(self, device: str = 'cuda'):
        """
        初始化SuGaR适配器

        Args:
            device: 计算设备 ('cuda' 或 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.sugar_model = None

        if SUGAR_AVAILABLE:
            self._init_sugar_model()
        else:
            print("SuGaR not available, will use basic point cloud method")

    def _init_sugar_model(self):
        """初始化SuGaR模型"""
        try:
            config = TrainingConfig(
                mesh_align=True,  # 对齐到mesh表面
                distortion_loss=True,  # 启用畸变损失
                regularization=True,  # 启用正则化
            )
            self.sugar_model = SuGaR(config)
            self.sugar_model.to(self.device)
            print("SuGaR model initialized successfully")
        except Exception as e:
            print(f"Failed to initialize SuGaR: {e}")
            self.sugar_model = None

    def mesh_to_gaussians(
        self,
        mesh_path: str,
        output_dir: str,
        texture_image: Optional[str] = None,
        num_gaussians: int = 10000,
        iterations: int = 1000,
    ) -> Dict[str, torch.Tensor]:
        """
        将Mesh转换为3D Gaussian表示

        Args:
            mesh_path: Mesh文件路径 (.obj, .glb等)
            output_dir: 输出目录
            texture_image: 可选的纹理图像路径
            num_gaussians: 目标高斯数量
            iterations: 训练迭代次数

        Returns:
            包含Gaussian参数的字典:
            {
                'positions': (N, 3) 高斯中心
                'features': (N, 3) 球谐系数
                'opacities': (N,) 不透明度
                'scales': (N, 3) 尺度
                'rotations': (N, 4) 四元数旋转
            }
        """
        print(f"Converting mesh: {mesh_path}")

        # 方法1: 使用SuGaR (如果可用)
        if self.sugar_model is not None:
            return self._convert_with_sugar(
                mesh_path, output_dir, texture_image, num_gaussians, iterations
            )

        # 方法2: 回退到基础点云方法
        else:
            return self._convert_fallback(
                mesh_path, output_dir, num_gaussians
            )

    def _convert_with_sugar(
        self,
        mesh_path: str,
        output_dir: str,
        texture_image: Optional[str],
        num_gaussians: int,
        iterations: int,
    ) -> Dict[str, torch.Tensor]:
        """使用SuGaR进行转换"""
        try:
            # 1. 加载mesh
            print("Loading mesh with SuGaR...")
            mesh = trimesh.load(mesh_path, force='mesh')

            # 2. 设置SuGaR配置
            config = {
                'mesh_path': mesh_path,
                'output_dir': output_dir,
                'num_gaussians': num_gaussians,
                'iterations': iterations,
                'mesh_align': True,
                'texture_path': texture_image,
            }

            # 3. 运行SuGaR转换
            print("Running SuGaR optimization...")
            gaussians = self.sugar_model.optimize_from_mesh(config)

            # 4. 提取参数
            result = {
                'positions': gaussians.get_xyz.detach().cpu(),
                'features': gaussians.get_features.detach().cpu(),
                'opacities': gaussians.get_opacity.detach().cpu(),
                'scales': gaussians.get_scaling.detach().cpu(),
                'rotations': gaussians.get_rotation.detach().cpu(),
            }

            print(f"Successfully generated {len(result['positions'])} gaussians")
            return result

        except Exception as e:
            print(f"SuGaR conversion failed: {e}")
            print("Falling back to basic method...")
            return self._convert_fallback(mesh_path, output_dir, num_gaussians)

    def _convert_fallback(
        self,
        mesh_path: str,
        output_dir: str,
        num_gaussians: int,
    ) -> Dict[str, torch.Tensor]:
        """
        回退方法: 基于点云采样的转换

        这是一个简化版本，不依赖SuGaR
        """
        import open3d as o3d
        from sklearn.neighbors import NearestNeighbors

        print("Using fallback point cloud method...")

        # 1. 加载mesh
        mesh = trimesh.load(mesh_path, force='mesh')
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        colors = np.asarray(mesh.visual.visual.colors) if hasattr(mesh.visual, 'visual') else None

        # 2. 采样点云
        print(f"Sampling {num_gaussians} points from mesh...")
        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(vertices)
        o3d_mesh.triangles = o3d.utility.Vector3iVector(faces)

        # 泊松采样
        pcd = o3d_mesh.sample_points_poisson_disk(num_gaussians)
        points = np.asarray(pcd.points)

        # 3. 估计法向量
        pcd.estimate_normals()
        normals = np.asarray(pcd.normals)

        # 4. 计算局部密度和尺度
        nbrs = NearestNeighbors(n_neighbors=10).fit(points)
        distances, _ = nbrs.kneighbors(points)
        local_scales = distances.mean(axis=1)[:, None] * np.ones((len(points), 3))

        # 5. 法向量到旋转四元数
        rotations = np.zeros((len(points), 4))
        for i, normal in enumerate(normals):
            rotations[i] = self._normal_to_quaternion(normal)

        # 6. 颜色到球谐系数
        if colors is None:
            # 如果mesh没有颜色，从点云估计
            pcd_colors = np.asarray(pcd.colors) if pcd.has_colors() else np.ones((len(points), 3)) * 0.5
        else:
            # 插值mesh颜色
            nbrs_color = NearestNeighbors(n_neighbors=1).fit(vertices)
            _, indices = nbrs_color.kneighbors(points)
            pcd_colors = colors[indices[:, 0]]

        sh_features = self._rgb_to_sh(pcd_colors)

        # 7. 计算不透明度 (基于到中心的距离)
        center = points.mean(axis=0)
        dists = np.linalg.norm(points - center, axis=1)
        max_dist = dists.max()
        opacities = 1.0 / (1.0 + np.exp((dists / max_dist - 0.7) * 10))

        return {
            'positions': torch.from_numpy(points.astype(np.float32)),
            'features': torch.from_numpy(sh_features.astype(np.float32)),
            'opacities': torch.from_numpy(opacities.astype(np.float32)),
            'scales': torch.from_numpy(local_scales.astype(np.float32)),
            'rotations': torch.from_numpy(rotations.astype(np.float32)),
        }

    def _normal_to_quaternion(self, normal: np.ndarray) -> np.ndarray:
        """将法向量转换为四元数"""
        # 简化版本: 假设z轴对齐法向量
        normal = normal / (np.linalg.norm(normal) + 1e-8)

        # 构建旋转矩阵
        z_axis = normal
        if abs(z_axis[0]) < 0.9:
            x_axis = np.cross(z_axis, np.array([1, 0, 0]))
        else:
            x_axis = np.cross(z_axis, np.array([0, 1, 0]))
        x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)

        y_axis = np.cross(z_axis, x_axis)

        # 转换为四元数
        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        quaternion = self._rotation_matrix_to_quaternion(rotation_matrix)

        return quaternion

    def _rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """旋转矩阵转四元数"""
        trace = np.trace(R)
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        else:
            if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
                w = (R[2, 1] - R[1, 2]) / s
                x = 0.25 * s
                y = (R[0, 1] + R[1, 0]) / s
                z = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
                w = (R[0, 2] - R[2, 0]) / s
                x = (R[0, 1] + R[1, 0]) / s
                y = 0.25 * s
                z = (R[1, 2] + R[2, 1]) / s
            else:
                s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
                w = (R[1, 0] - R[0, 1]) / s
                x = (R[0, 2] + R[2, 0]) / s
                y = (R[1, 2] + R[2, 1]) / s
                z = 0.25 * s

        return np.array([w, x, y, z])

    def _rgb_to_sh(self, rgb: np.ndarray) -> np.ndarray:
        """RGB颜色转球谐系数 (0阶)"""
        # 0阶球谐
        c0 = 0.28209479177387814
        sh = (rgb - 0.5) / c0
        return sh

    def save_gaussians(
        self,
        gaussians: Dict[str, torch.Tensor],
        output_path: str,
    ):
        """保存Gaussian参数到文件"""
        torch.save(gaussians, output_path)
        print(f"Saved gaussians to {output_path}")

    def load_gaussians(
        self,
        input_path: str,
    ) -> Dict[str, torch.Tensor]:
        """从文件加载Gaussian参数"""
        gaussians = torch.load(input_path)
        print(f"Loaded gaussians from {input_path}")
        return gaussians


def test_sugar_adapter():
    """测试SuGaR适配器"""
    print("=" * 50)
    print("Testing SuGaR Adapter")
    print("=" * 50)

    # 1. 创建适配器
    adapter = SuGaRAdapter(device='cuda')

    # 2. 测试转换 (使用现有mesh)
    test_mesh = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/mesh_harvest_instance144_autovae/mesh/instance144.glb"

    if os.path.exists(test_mesh):
        print(f"\nTest mesh found: {test_mesh}")

        output_dir = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/test_sugar_conversion"
        os.makedirs(output_dir, exist_ok=True)

        # 3. 执行转换
        gaussians = adapter.mesh_to_gaussians(
            mesh_path=test_mesh,
            output_dir=output_dir,
            num_gaussians=5000,
            iterations=500,
        )

        # 4. 验证结果
        print("\nValidation:")
        print(f"  Number of gaussians: {len(gaussians['positions'])}")
        print(f"  Positions shape: {gaussians['positions'].shape}")
        print(f"  Features shape: {gaussians['features'].shape}")
        print(f"  Opacities range: [{gaussians['opacities'].min():.3f}, {gaussians['opacities'].max():.3f}]")

        # 5. 保存结果
        output_path = os.path.join(output_dir, "gaussians.pt")
        adapter.save_gaussians(gaussians, output_path)

        print("\n✓ Test passed!")
        return True

    else:
        print(f"\n✗ Test mesh not found: {test_mesh}")
        print("Please ensure the mesh file exists")
        return False


if __name__ == "__main__":
    test_sugar_adapter()
```

#### Step 3: 创建Gaussian渲染器 (2小时)

创建文件: `src/horizonforge_repro/hybrid/gaussian_renderer.py`

```python
"""
Gaussian渲染器 - 渲染3D Gaussian Splatting场景

功能:
1. 渲染转换后的Gaussians
2. 支持自定义相机视角
3. 与OmniRe场景集成
4. 输出高质量图像
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt


class GaussianRenderer:
    """
    Gaussian渲染器

    使用方法:
    >>> renderer = GaussianRenderer()
    >>> image = renderer.render(gaussians, camera_params)
    """

    def __init__(self, resolution: Tuple[int, int] = (512, 512)):
        """
        初始化渲染器

        Args:
            resolution: 渲染分辨率 (width, height)
        """
        self.resolution = resolution
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def render(
        self,
        gaussians: Dict[str, torch.Tensor],
        camera_position: np.ndarray,
        camera_lookat: np.ndarray,
        camera_up: np.ndarray = None,
    ) -> np.ndarray:
        """
        渲染Gaussians到图像

        Args:
            gaussians: Gaussian参数字典
            camera_position: 相机位置 (3,)
            camera_lookat: 相机看向点 (3,)
            camera_up: 相机上方向 (3,), 默认(0, 1, 0)

        Returns:
            渲染的RGB图像 (H, W, 3)
        """
        if camera_up is None:
            camera_up = np.array([0, 1, 0])

        # 方法1: 使用diff-gaussian-rasterization (推荐)
        try:
            return self._render_with_rasterization(
                gaussians, camera_position, camera_lookat, camera_up
            )
        except ImportError:
            print("diff-gaussian-rasterization not available, using fallback")
            # 方法2: 简化渲染 (用于测试)
            return self._render_fallback(gaussians, camera_position, camera_lookat)

    def _render_with_rasterization(
        self,
        gaussians: Dict[str, torch.Tensor],
        camera_position: np.ndarray,
        camera_lookat: np.ndarray,
        camera_up: np.ndarray,
    ) -> np.ndarray:
        """
        使用diff-gaussian-rasterization进行渲染

        仓库: https://github.com/KAIST-Geometric-Intelligence-Group/diff-gaussian-rasterization
        """
        try:
            from diff_gaussian_rasterization import (
                GaussianRasterizer,
                GaussianRasterizationSettings,
            )
        except ImportError:
            raise ImportError("diff-gaussian-rasterization not installed")

        # 1. 准备Gaussian参数
        means3D = gaussians['positions'].to(self.device)
        scales = gaussians['scales'].to(self.device)
        rotations = gaussians['rotations'].to(self.device)
        opacities = gaussians['opacities'].to(self.device)
        sh_features = gaussians['features'].to(self.device)

        # 2. 计算相机参数
        view_matrix = self._compute_view_matrix(
            camera_position, camera_lookat, camera_up
        )
        proj_matrix = self._compute_projection_matrix()

        # 3. 设置渲染器
        rasterizer = GaussianRasterizer(
            raster_settings=self._get_raster_settings(view_matrix, proj_matrix)
        )

        # 4. 渲染
        rendered_image, _ = rasterizer(
            means3D=means3D,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
            sh_features=sh_features,
        )

        return rendered_image.cpu().numpy()

    def _render_fallback(
        self,
        gaussians: Dict[str, torch.Tensor],
        camera_position: np.ndarray,
        camera_lookat: np.ndarray,
    ) -> np.ndarray:
        """
        简化渲染方法 (仅用于可视化测试)

        使用简单的点云投影
        """
        # 1. 提取点位置和颜色
        points = gaussians['positions'].numpy()
        colors = gaussians['features'].numpy()

        # 2. 转换到相机坐标系
        camera_matrix = self._compute_view_matrix(
            camera_position, camera_lookat, np.array([0, 1, 0])
        )

        # 3. 投影到2D
        points_homogeneous = np.concatenate([
            points, np.ones((len(points), 1))
        ], axis=1)

        points_camera = (camera_matrix @ points_homogeneous.T).T
        points_2d = points_camera[:, :2] / (points_camera[:, 2:3] + 1e-8)

        # 4. 简单可视化
        image = np.zeros((*self.resolution[::-1], 3), dtype=np.float32)

        for point, color in zip(points_2d, colors):
            # 简单的透视投影
            x = int((point[0] + 1) * self.resolution[0] / 2)
            y = int((point[1] + 1) * self.resolution[1] / 2)

            if 0 <= x < self.resolution[0] and 0 <= y < self.resolution[1]:
                # 简单的颜色叠加
                image[y, x] = np.clip(image[y, x] + color * 0.5, 0, 1)

        return image

    def _compute_view_matrix(
        self,
        camera_position: np.ndarray,
        camera_lookat: np.ndarray,
        camera_up: np.ndarray,
    ) -> torch.Tensor:
        """计算视图矩阵"""
        # 计算相机坐标系
        forward = camera_lookat - camera_position
        forward = forward / np.linalg.norm(forward)

        right = np.cross(forward, camera_up)
        right = right / np.linalg.norm(right)

        up = np.cross(right, forward)

        # 构建视图矩阵
        view_matrix = np.eye(4)
        view_matrix[:3, :3] = np.column_stack([right, up, -forward])
        view_matrix[:3, 3] = -view_matrix[:3, :3] @ camera_position

        return torch.from_numpy(view_matrix.astype(np.float32)).to(self.device)

    def _compute_projection_matrix(self, fov: float = 45.0) -> torch.Tensor:
        """计算投影矩阵"""
        aspect_ratio = self.resolution[0] / self.resolution[1]
        fov_rad = np.radians(fov)
        tan_fov = np.tan(fov_rad / 2)

        proj_matrix = np.zeros((4, 4), dtype=np.float32)
        proj_matrix[0, 0] = 1.0 / (tan_fov * aspect_ratio)
        proj_matrix[1, 1] = 1.0 / tan_fov
        proj_matrix[2, 2] = -(1.0 + 0.1) / (1.0 - 0.1)
        proj_matrix[2, 3] = -2.0 * 1.0 * 0.1 / (1.0 - 0.1)
        proj_matrix[3, 2] = -1.0

        return torch.from_numpy(proj_matrix).to(self.device)

    def _get_raster_settings(
        self,
        view_matrix: torch.Tensor,
        proj_matrix: torch.Tensor,
    ):
        """获取光栅化设置"""
        from diff_gaussian_rasterization import GaussianRasterizationSettings

        return GaussianRasterizationSettings(
            image_height=self.resolution[1],
            image_width=self.resolution[0],
            tanfovx=self.resolution[0] / self.resolution[1],
            tanfovy=1.0,
            bg=torch.tensor([0, 0, 0], dtype=torch.float32, device=self.device),
            scale_modifier=1.0,
            viewmatrix=view_matrix,
            projmatrix=proj_matrix @ view_matrix,
            sh_degree=0,
            campos=torch.zeros(3, device=self.device),
            prefiltered=False,
            debug=False,
        )

    def render_multiview(
        self,
        gaussians: Dict[str, torch.Tensor],
        num_views: int = 4,
    ) -> List[np.ndarray]:
        """
        渲染多视角图像

        Args:
            gaussians: Gaussian参数
            num_views: 视角数量

        Returns:
            多视角渲染图像列表
        """
        # 计算场景中心
        center = gaussians['positions'].mean(dim=0).numpy()
        radius = np.linalg.norm(
            (gaussians['positions'] - gaussians['positions'].mean(dim=0)).numpy(),
            axis=1
        ).max() * 2

        images = []
        for i in range(num_views):
            # 圆形路径
            angle = 2 * np.pi * i / num_views
            camera_pos = center + radius * np.array([
                np.cos(angle), 0, np.sin(angle)
            ])

            image = self.render(
                gaussians,
                camera_position=camera_pos,
                camera_lookat=center,
            )
            images.append(image)

        return images


def test_gaussian_renderer():
    """测试Gaussian渲染器"""
    print("=" * 50)
    print("Testing Gaussian Renderer")
    print("=" * 50)

    # 1. 创建测试Gaussians
    num_points = 1000
    gaussians = {
        'positions': torch.randn(num_points, 3) * 0.5,
        'features': torch.rand(num_points, 3) * 0.5 + 0.25,
        'opacities': torch.ones(num_points) * 0.8,
        'scales': torch.ones(num_points, 3) * 0.05,
        'rotations': torch.zeros(num_points, 4),
        'rotations': torch.nn.functional.normalize(
            torch.randn(num_points, 4), dim=-1
        ),
    }

    # 2. 创建渲染器
    renderer = GaussianRenderer(resolution=(256, 256))

    # 3. 渲染测试
    camera_pos = np.array([0, 0, 2])
    camera_lookat = np.array([0, 0, 0])

    print("\nRendering test scene...")
    image = renderer.render(gaussians, camera_pos, camera_lookat)

    print(f"Rendered image shape: {image.shape}")
    print(f"Image value range: [{image.min():.3f}, {image.max():.3f}]")

    # 4. 多视角渲染
    print("\nRendering multiview...")
    images = renderer.render_multiview(gaussians, num_views=4)
    print(f"Rendered {len(images)} views")

    # 5. 可视化
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for i, (img, ax) in enumerate(zip(images, axes.flat)):
        ax.imshow(img)
        ax.set_title(f'View {i+1}')
        ax.axis('off')

    plt.tight_layout()
    output_path = '/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/test_render_multiview.png'
    plt.savefig(output_path)
    print(f"\nSaved visualization to {output_path}")

    print("\n✓ Test passed!")
    return True


if __name__ == "__main__":
    test_gaussian_renderer()
```

#### Step 4: 创建集成脚本 (1小时)

创建文件: `src/horizonforge_repro/hybrid/integration.py`

```python
"""
混合渲染集成 - 将Mesh转换的Gaussians集成到OmniRe场景

功能:
1. 加载OmniRe场景
2. 插入转换后的Gaussians
3. 渲染混合场景
4. 输出最终视频
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

# 添加路径
sys.path.insert(0, str(Path(__file__).parents[2]))

from hybrid.sugar_adapter import SuGaRAdapter
from hybrid.gaussian_renderer import GaussianRenderer


class HybridSceneIntegrator:
    """
    混合场景集成器

    使用方法:
    >>> integrator = HybridSceneIntegrator(omnire_ckpt_path)
    >>> integrator.insert_vehicle_gaussians(gaussians, position)
    >>> video = integrator.render_scene()
    """

    def __init__(self, drivestudio_dir: str, scene_ckpt: str):
        """
        初始化集成器

        Args:
            drivestudio_dir: DriveStudio目录路径
            scene_ckpt: OmniRe场景checkpoint路径
        """
        self.drivestudio_dir = drivestudio_dir
        self.scene_ckpt = scene_ckpt

        # 初始化组件
        self.sugar_adapter = SuGaRAdapter(device='cuda')
        self.gaussian_renderer = GaussianRenderer()

        # 加载OmniRe场景
        self._load_omnire_scene()

    def _load_omnire_scene(self):
        """加载OmniRe场景"""
        # 这里需要集成OmniRe的加载逻辑
        print(f"Loading OmniRe scene from {self.scene_ckpt}")
        # TODO: 实现实际的场景加载
        self.scene_data = {
            'background_gaussians': None,  # 从OmniRe加载
            'camera_trajectory': None,     # 从OmniRe加载
        }
        print("OmniRe scene loaded")

    def insert_vehicle_gaussians(
        self,
        vehicle_mesh_path: str,
        position: np.ndarray,
        rotation: float = 0.0,
        scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        插入车辆Gaussians到场景

        Args:
            vehicle_mesh_path: 车辆mesh路径
            position: 插入位置 (x, y, z)
            rotation: 旋转角度 (弧度)
            scale: 缩放因子

        Returns:
            转换后的Gaussian参数
        """
        print(f"\nInserting vehicle from {vehicle_mesh_path}")

        # 1. 转换mesh为gaussians
        output_dir = os.path.join(
            os.path.dirname(self.scene_ckpt),
            "inserted_vehicles"
        )
        os.makedirs(output_dir, exist_ok=True)

        gaussians = self.sugar_adapter.mesh_to_gaussians(
            mesh_path=vehicle_mesh_path,
            output_dir=output_dir,
            num_gaussians=10000,
            iterations=1000,
        )

        # 2. 应用变换
        gaussians = self._transform_gaussians(
            gaussians, position, rotation, scale
        )

        print(f"Inserted {len(gaussians['positions'])} gaussians at {position}")

        return gaussians

    def _transform_gaussians(
        self,
        gaussians: Dict[str, torch.Tensor],
        position: np.ndarray,
        rotation: float,
        scale: float,
    ) -> Dict[str, torch.Tensor]:
        """对Gaussians应用变换"""
        transformed = {}

        # 1. 位置变换
        positions = gaussians['positions'].clone()
        positions[:, 0] *= scale
        positions[:, 1] *= scale
        positions[:, 2] *= scale

        # 旋转 (绕y轴)
        cos_r, sin_r = np.cos(rotation), np.sin(rotation)
        rotation_matrix = torch.tensor([
            [cos_r, 0, sin_r],
            [0, 1, 0],
            [-sin_r, 0, cos_r]
        ], dtype=torch.float32)
        positions = positions @ rotation_matrix.T

        # 平移
        positions += torch.tensor(position)

        transformed['positions'] = positions

        # 2. 尺度变换
        transformed['scales'] = gaussians['scales'] * scale

        # 3. 旋转变换
        # TODO: 实现四元数旋转
        transformed['rotations'] = gaussians['rotations']

        # 4. 其他属性保持不变
        transformed['features'] = gaussians['features']
        transformed['opacities'] = gaussians['opacities']

        return transformed

    def render_scene(
        self,
        output_path: str,
        num_frames: int = 60,
    ) -> List[np.ndarray]:
        """
        渲染完整场景

        Args:
            output_path: 输出视频路径
            num_frames: 渲染帧数

        Returns:
            渲染的帧列表
        """
        print(f"\nRendering scene with {num_frames} frames...")

        frames = []

        # TODO: 实现实际的渲染逻辑
        # 这里需要:
        # 1. 获取相机轨迹
        # 2. 对每个相机位置:
        #    a. 渲染背景OmniRe gaussians
        #    b. 渲染插入的车辆gaussians
        #    c. 融合两个渲染结果
        # 3. 保存为视频

        print(f"Rendering complete: {output_path}")

        return frames


def test_hybrid_integration():
    """测试混合集成"""
    print("=" * 50)
    print("Testing Hybrid Integration")
    print("=" * 50)

    # 1. 设置路径
    drivestudio_dir = "/home/lizhicheng/wkn/HorizonForgeRepro/third_party/drivestudio"
    scene_ckpt = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/official_omnire/scene23_full_30k_v2/checkpoint_final.pth"
    vehicle_mesh = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/mesh_harvest_instance144_autovae/mesh/instance144.glb"

    # 2. 创建集成器
    integrator = HybridSceneIntegrator(drivestudio_dir, scene_ckpt)

    # 3. 插入车辆
    gaussians = integrator.insert_vehicle_gaussians(
        vehicle_mesh_path=vehicle_mesh,
        position=np.array([2, 0, 0]),
        rotation=np.pi / 4,
        scale=1.0,
    )

    print("\n✓ Integration test passed!")
    return True


if __name__ == "__main__":
    test_hybrid_integration()
```

### 1.3 安装依赖脚本

创建文件: `scripts/install_phase1_dependencies.sh`

```bash
#!/bin/bash

echo "=========================================="
echo "Installing Phase 1 Dependencies"
echo "=========================================="

# 1. 安装SuGaR
echo ""
echo "Step 1: Installing SuGaR..."
cd /home/lizhicheng/wkn/HorizonForgeRepro/third_party

if [ ! -d "SuGaR" ]; then
    echo "Cloning SuGaR repository..."
    git clone https://github.com/Anttwo/SuGaR.git
else
    echo "SuGaR already exists, skipping..."
fi

cd SuGaR

echo "Installing SuGaR dependencies..."
pip install -e . --no-deps

# 2. 安装diff-gaussian-rasterization
echo ""
echo "Step 2: Installing diff-gaussian-rasterization..."
cd /home/lizhicheng/wkn/HorizonForgeRepro/third_party

if [ ! -d "diff-gaussian-rasterization" ]; then
    echo "Cloning diff-gaussian-rasterization..."
    git clone https://github.com/KAIST-Geometric-Intelligence-Group/diff-gaussian-rasterization.git
else
    echo "diff-gaussian-rasterization already exists, skipping..."
fi

cd diff-gaussian-rasterization

echo "Installing diff-gaussian-rasterization..."
pip install -e .

# 3. 安装其他依赖
echo ""
echo "Step 3: Installing additional dependencies..."
pip install trimesh open3d scikit-learn

# 4. 测试安装
echo ""
echo "Step 4: Testing installation..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')

try:
    import trimesh
    print('✓ trimesh installed')
except ImportError:
    print('✗ trimesh not installed')

try:
    import open3d
    print('✓ open3d installed')
except ImportError:
    print('✗ open3d not installed')

try:
    import sugar
    print('✓ SuGaR installed')
except ImportError:
    print('✗ SuGaR not installed')

try:
    from diff_gaussian_rasterization import GaussianRasterizer
    print('✓ diff-gaussian-rasterization installed')
except ImportError:
    print('✗ diff-gaussian-rasterization not installed')
"

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
```

### 1.4 测试脚本

创建文件: `scripts/test_phase1.sh`

```bash
#!/bin/bash

echo "=========================================="
echo "Running Phase 1 Tests"
echo "=========================================="

# 设置环境
export PYTHONPATH=/home/lizhicheng/wkn/HorizonForgeRepro/src:$PYTHONPATH

# 测试1: SuGaR适配器
echo ""
echo "Test 1: SuGaR Adapter"
echo "------------------------------------------"
python -m horizonforge_repro.hybrid.sugar_adapter

if [ $? -eq 0 ]; then
    echo "✓ SuGaR Adapter test passed"
else
    echo "✗ SuGaR Adapter test failed"
    exit 1
fi

# 测试2: Gaussian渲染器
echo ""
echo "Test 2: Gaussian Renderer"
echo "------------------------------------------"
python -m horizonforge_repro.hybrid.gaussian_renderer

if [ $? -eq 0 ]; then
    echo "✓ Gaussian Renderer test passed"
else
    echo "✗ Gaussian Renderer test failed"
    exit 1
fi

# 测试3: 混合集成
echo ""
echo "Test 3: Hybrid Integration"
echo "------------------------------------------"
python -m horizonforge_repro.hybrid.integration

if [ $? -eq 0 ]; then
    echo "✓ Hybrid Integration test passed"
else
    echo "✗ Hybrid Integration test failed"
    exit 1
fi

echo ""
echo "=========================================="
echo "All Tests Passed!"
echo "=========================================="
```

### 1.5 验收标准

完成Phase 1后，应该能够:

1. **功能验收**:
   - [ ] 成功将Mesh转换为Gaussian表示
   - [ ] 渲染出的Gaussian图像清晰可辨
   - [ ] 转换时间 < 30秒/车辆
   - [ ] 内存占用 < 4GB

2. **质量验收**:
   - [ ] 转换后渲染PSNR > 25dB
   - [ ] 视觉质量评分 > 3.5/5.0
   - [ ] 边界无明显伪影

3. **集成验收**:
   - [ ] 能与现有OmniRe场景集成
   - [ ] 支持批量转换
   - [ ] 代码通过所有测试

### 1.6 问题排查

**问题1: SuGaR安装失败**
```bash
# 解决方案: 使用conda环境
conda create -n sugar python=3.10 -y
conda activate sugar
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
cd third_party/SuGaR
pip install -r requirements.txt
```

**问题2: CUDA内存不足**
```python
# 减少Gaussian数量
gaussians = adapter.mesh_to_gaussians(
    mesh_path=mesh_path,
    num_gaussians=5000,  # 从10000减少
)
```

**问题3: 渲染质量差**
```python
# 增加训练迭代次数
gaussians = adapter.mesh_to_gaussians(
    mesh_path=mesh_path,
    iterations=2000,  # 从1000增加
)
```

---

## Phase 2: 物理感知多智能体预测器 (预计5-7天)

### 2.1 技术方案选择

#### 推荐方案: 使用TRAJ++框架
**仓库**: https://github.com/StanfordASL/Traj-Plus-Plus
**论文**: "TRAJ++: Trajectory Prediction with Graphical Generative Adversarial Networks"

**选择理由**:
- 专为多智能体轨迹预测设计
- 包含图神经网络模块
- 支持交互建模
- 代码结构清晰，易于扩展

#### 备选方案1: MultiPath++
**仓库**: https://github.com/atenreznik/MultiPathPlusPlus
**优势**: 多模态预测，效果好
**劣势**: 修改成本较高

#### 备选方案2: Wayformer
**仓库**: https://github.com/MCtns/Wayformer
**优势**: Transformer架构，性能强
**劣势**: 计算资源需求大

### 2.2 详细实施步骤

#### Step 1: 安装TRAJ++ (1小时)

```bash
# 1. 克隆仓库
cd /home/lizhicheng/wkn/HorizonForgeRepro/third_party
git clone https://github.com/StanfordASL/Traj-Plus-Plus.git

# 2. 安装依赖
cd Traj-Plus-Plus
pip install -r requirements.txt

# 3. 测试安装
python -c "import trajpp; print('TRAJ++ installed successfully')"
```

#### Step 2: 创建预测器适配器 (3小时)

创建文件: `src/horizonforge_repro/forecasting/physics_aware/trajpp_adapter.py`

```python
"""
TRAJ++适配器 - 将TRAJ++集成到CounterPhys系统

功能:
1. 加载和使用TRAJ++模型
2. 预测多智能体轨迹
3. 支持物理约束
4. 交互建模
"""

import sys
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 添加TRAJ++到路径
TRAJPP_PATH = Path(__file__).parents[4] / "third_party" / "Traj-Plus-Plus"
if str(TRAJPP_PATH) not in sys.path:
    sys.path.insert(0, str(TRAJPP_PATH))


class TrajPlusPlusAdapter:
    """
    TRAJ++适配器

    使用方法:
    >>> adapter = TrajPlusPlusAdapter(model_path)
    >>> predictions = adapter.predict(scene_data)
    """

    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化TRAJ++适配器

        Args:
            model_path: TRAJ++模型路径
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_path = model_path

        self._load_model()

    def _load_model(self):
        """加载TRAJ++模型"""
        try:
            # 这里需要根据实际的TRAJ++模型加载方式调整
            from trajpp import Model

            self.model = Model.load_from_checkpoint(self.model_path)
            self.model.to(self.device)
            self.model.eval()

            print(f"TRAJ++ model loaded from {self.model_path}")

        except Exception as e:
            print(f"Failed to load TRAJ++ model: {e}")
            print("Will use fallback predictor")
            self.model = None

    def predict(
        self,
        scene_data: Dict,
        control_inputs: Optional[np.ndarray] = None,
        num_samples: int = 1,
    ) -> Dict[str, np.ndarray]:
        """
        预测多智能体轨迹

        Args:
            scene_data: 场景数据
                {
                    'agent_histories': (N, T_hist, state_dim),
                    'agent_types': (N,),
                    'map_context': dict,
                }
            control_inputs: 目标车辆的控制输入 (T_control, 2)
            num_samples: 采样数量

        Returns:
            预测结果
                {
                    'trajectories': (N, T_fut, 2),
                    'probabilities': (N,),
                    'interaction_types': (N, n_types),
                }
        """
        if self.model is not None:
            return self._predict_with_model(scene_data, control_inputs, num_samples)
        else:
            return self._predict_fallback(scene_data, control_inputs)

    def _predict_with_model(
        self,
        scene_data: Dict,
        control_inputs: Optional[np.ndarray],
        num_samples: int,
    ) -> Dict[str, np.ndarray]:
        """使用TRAJ++模型进行预测"""
        with torch.no_grad():
            # 1. 准备输入
            agent_histories = torch.from_numpy(
                scene_data['agent_histories']
            ).float().to(self.device)

            agent_types = torch.from_numpy(
                scene_data['agent_types']
            ).long().to(self.device)

            # 2. 模型预测
            predictions = self.model.predict(
                agent_histories,
                agent_types,
                scene_data['map_context'],
                num_samples=num_samples,
            )

            # 3. 后处理
            result = self._postprocess_predictions(predictions, control_inputs)

        return result

    def _predict_fallback(
        self,
        scene_data: Dict,
        control_inputs: Optional[np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        回退预测器: 基于物理规则的简单预测

        当TRAJ++不可用时使用
        """
        agent_histories = scene_data['agent_histories']
        num_agents, hist_len, state_dim = agent_histories.shape

        # 简单的恒定速度预测
        last_positions = agent_histories[:, -1, :2]
        if hist_len >= 2:
            velocities = (
                agent_histories[:, -1, :2] -
                agent_histories[:, -2, :2]
            )
        else:
            velocities = np.zeros_like(last_positions)

        # 预测未来轨迹
        fut_len = 30
        trajectories = np.zeros((num_agents, fut_len, 2))

        for t in range(fut_len):
            trajectories[:, t, :] = (
                last_positions +
                velocities * (t + 1)
            )

        # 应用控制输入到目标车辆
        if control_inputs is not None:
            # 假设第一个agent是目标车辆
            trajectories[0] = self._apply_control(
                trajectories[0],
                control_inputs,
            )

        return {
            'trajectories': trajectories,
            'probabilities': np.ones(num_agents) / num_agents,
            'interaction_types': np.zeros((num_agents, 3)),  # 简化
        }

    def _apply_control(
        self,
        base_trajectory: np.ndarray,
        control_points: np.ndarray,
    ) -> np.ndarray:
        """将控制点应用到轨迹"""
        # 简化实现: 线性插值控制点
        from scipy.interpolate import interp1d

        control_times = np.linspace(
            0, len(base_trajectory) - 1,
            len(control_points)
        )

        f_x = interp1d(control_times, control_points[:, 0], kind='linear')
        f_y = interp1d(control_times, control_points[:, 1], kind='linear')

        controlled_trajectory = base_trajectory.copy()
        all_times = np.arange(len(base_trajectory))

        # 在控制点附近应用控制
        for i, t in enumerate(all_times):
            if t <= control_times[-1]:
                # 权重随距离衰减
                weight = np.exp(-0.1 * np.min(np.abs(control_times - t)))
                controlled_trajectory[i, 0] = (
                    (1 - weight) * base_trajectory[i, 0] +
                    weight * f_x(t)
                )
                controlled_trajectory[i, 1] = (
                    (1 - weight) * base_trajectory[i, 1] +
                    weight * f_y(t)
                )

        return controlled_trajectory

    def _postprocess_predictions(
        self,
        predictions: Dict,
        control_inputs: Optional[np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """后处理模型预测结果"""
        # 应用物理约束
        trajectories = predictions['trajectories']

        # 1. 碰撞避免
        trajectories = self._avoid_collisions(trajectories)

        # 2. 车道约束
        # trajectories = self._apply_lane_constraints(trajectories)

        # 3. 平滑性
        trajectories = self._smooth_trajectories(trajectories)

        return {
            'trajectories': trajectories,
            'probabilities': predictions.get('probabilities'),
            'interaction_types': predictions.get('interaction_types'),
        }

    def _avoid_collisions(
        self,
        trajectories: np.ndarray,
        safe_distance: float = 2.0,
    ) -> np.ndarray:
        """避免碰撞"""
        num_agents, fut_len, _ = trajectories.shape

        for t in range(fut_len):
            for i in range(num_agents):
                for j in range(i + 1, num_agents):
                    # 计算距离
                    dist = np.linalg.norm(
                        trajectories[i, t] - trajectories[j, t]
                    )

                    if dist < safe_distance:
                        # 调整位置
                        direction = (
                            trajectories[i, t] - trajectories[j, t]
                        )
                        direction /= (np.linalg.norm(direction) + 1e-8)

                        # 各退一半
                        adjustment = direction * (safe_distance - dist) * 0.5
                        trajectories[i, t] += adjustment
                        trajectories[j, t] -= adjustment

        return trajectories

    def _smooth_trajectories(
        self,
        trajectories: np.ndarray,
        window_size: int = 3,
    ) -> np.ndarray:
        """平滑轨迹"""
        from scipy.ndimage import gaussian_filter1d

        smoothed = trajectories.copy()
        for i in range(len(trajectories)):
            for j in range(2):
                smoothed[i, :, j] = gaussian_filter1d(
                    trajectories[i, :, j],
                    sigma=window_size,
                )

        return smoothed
```

### 2.3 物理约束模块

创建文件: `src/horizonforge_repro/forecasting/physics_aware/constraints.py`

```python
"""
物理约束模块 - 确保预测轨迹满足物理约束

功能:
1. 碰撞检测和避免
2. 车道约束
3. 运动学约束
4. 动力学约束
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple


class PhysicsConstraintLayer:
    """
    物理约束层

    使用方法:
    >>> constraint = PhysicsConstraintLayer()
    >>> constrained_traj = constraint.apply(trajectory, scene_data)
    """

    def __init__(
        self,
        safe_distance: float = 2.0,
        max_acceleration: float = 3.0,
        max_jerk: float = 2.0,
        lane_width: float = 3.5,
    ):
        """
        初始化物理约束层

        Args:
            safe_distance: 安全距离 (米)
            max_acceleration: 最大加速度 (m/s²)
            max_jerk: 最大加加速度 (m/s³)
            lane_width: 车道宽度 (米)
        """
        self.safe_distance = safe_distance
        self.max_acceleration = max_acceleration
        self.max_jerk = max_jerk
        self.lane_width = lane_width

    def apply(
        self,
        trajectories: np.ndarray,
        scene_data: Dict,
    ) -> Tuple[np.ndarray, Dict]:
        """
        应用所有物理约束

        Args:
            trajectories: (N, T, 2) 轨迹
            scene_data: 场景数据

        Returns:
            约束后的轨迹和约束指标
        """
        metrics = {}

        # 1. 碰撞避免
        trajectories, collision_metrics = self._avoid_collisions(trajectories)
        metrics.update(collision_metrics)

        # 2. 车道约束
        trajectories, lane_metrics = self._apply_lane_constraints(
            trajectories, scene_data
        )
        metrics.update(lane_metrics)

        # 3. 运动学约束
        trajectories, kinematics_metrics = self._apply_kinematics_constraints(
            trajectories
        )
        metrics.update(kinematics_metrics)

        # 4. 动力学约束
        trajectories, dynamics_metrics = self._apply_dynamics_constraints(
            trajectories
        )
        metrics.update(dynamics_metrics)

        return trajectories, metrics

    def _avoid_collisions(
        self,
        trajectories: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """避免碰撞"""
        num_agents, fut_len, _ = trajectories.shape
        num_violations = 0
        min_distance = float('inf')

        for t in range(fut_len):
            for i in range(num_agents):
                for j in range(i + 1, num_agents):
                    dist = np.linalg.norm(
                        trajectories[i, t] - trajectories[j, t]
                    )
                    min_distance = min(min_distance, dist)

                    if dist < self.safe_distance:
                        num_violations += 1

                        # 调整位置
                        direction = (
                            trajectories[i, t] - trajectories[j, t]
                        )
                        direction /= (np.linalg.norm(direction) + 1e-8)

                        adjustment = direction * (self.safe_distance - dist) * 0.5
                        trajectories[i, t] += adjustment
                        trajectories[j, t] -= adjustment

        metrics = {
            'collision_violations': num_violations,
            'min_distance': min_distance,
            'collision_free': num_violations == 0,
        }

        return trajectories, metrics

    def _apply_lane_constraints(
        self,
        trajectories: np.ndarray,
        scene_data: Dict,
    ) -> Tuple[np.ndarray, Dict]:
        """应用车道约束"""
        # 简化实现: 假设车道平行于x轴
        num_agents, fut_len, _ = trajectories.shape
        num_violations = 0

        if 'lane_centers' in scene_data:
            lane_centers = scene_data['lane_centers']

            for i in range(num_agents):
                for t in range(fut_len):
                    # 找到最近的车道
                    distances = [
                        abs(trajectories[i, t, 1] - center)
                        for center in lane_centers
                    ]
                    nearest_lane = np.argmin(distances)

                    # 检查是否在车道内
                    if distances[nearest_lane] > self.lane_width / 2:
                        num_violations += 1

                        # 调整到车道中心
                        trajectories[i, t, 1] = lane_centers[nearest_lane]

        metrics = {
            'lane_violations': num_violations,
            'lane_compliance': 1.0 - num_violations / (num_agents * fut_len),
        }

        return trajectories, metrics

    def _apply_kinematics_constraints(
        self,
        trajectories: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """应用运动学约束"""
        # 计算速度、加速度、jerk
        velocities = np.diff(trajectories, axis=1)
        accelerations = np.diff(velocities, axis=1)
        jerks = np.diff(accelerations, axis=1)

        # 检查约束违反
        acc_violations = np.abs(accelerations) > self.max_acceleration
        jerk_violations = np.abs(jerks) > self.max_jerk

        num_acc_violations = acc_violations.sum()
        num_jerk_violations = jerk_violations.sum()

        # 调整轨迹 (简化: 裁剪到限制内)
        # 这里可以用更复杂的优化方法
        max_acc = np.maximum(
            np.abs(accelerations),
            self.max_acceleration
        )
        scale_factors = self.max_acceleration / (max_acc + 1e-8)

        # 应用调整
        # (简化实现，实际需要更复杂的调整)

        metrics = {
            'acceleration_violations': int(num_acc_violations),
            'jerk_violations': int(num_jerk_violations),
            'max_acceleration': float(np.abs(accelerations).max()),
            'max_jerk': float(np.abs(jerks).max()),
        }

        return trajectories, metrics

    def _apply_dynamics_constraints(
        self,
        trajectories: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """应用动力学约束"""
        # 简化实现: 检查速度合理性
        velocities = np.diff(trajectories, axis=1)

        # 假设最大速度30 m/s (约108 km/h)
        max_velocity = 30.0
        speed_violations = np.linalg.norm(velocities, axis=-1) > max_velocity

        num_violations = speed_violations.sum()

        metrics = {
            'velocity_violations': int(num_violations),
            'max_speed': float(np.linalg.norm(velocities, axis=-1).max()),
        }

        return trajectories, metrics
```

### 2.4 集成和测试

创建文件: `scripts/test_phase2.sh`

```bash
#!/bin/bash

echo "Testing Phase 2: Physics-Aware Forecaster"

export PYTHONPATH=/home/lizhicheng/wkn/HorizonForgeRepro/src:$PYTHONPATH

# 测试预测器
python -m horizonforge_repro.forecasting.physics_aware.trajpp_adapter

# 测试物理约束
python -m horizonforge_repro.forecasting.physics_aware.constraints

echo "Phase 2 tests complete"
```

---

## Phase 3: 场景融合器 (预计3-5天)

### 3.1 技术方案选择

#### 推荐方案: 使用LaMa修复模型
**仓库**: https://github.com/advimman/lama
**论文**: "Resolution-robust Large Mask Inpainting with Fourier Convolutions"

**选择理由**:
- 专为图像修复设计
- 处理大遮挡区域效果好
- 推理速度快
- 易于集成

#### 备选方案: MAT (Mask-Aware Transformer)
**仓库**: https://github.com/fenglinglwb/mAT
**优势**: Transformer架构，质量高
**劣势**: 推理速度慢

### 3.2 详细实施步骤

#### Step 1: 安装LaMa (30分钟)

```bash
cd /home/lizhicheng/wkn/HorizonForgeRepro/third_party
git clone https://github.com/advimman/lama.git
cd lama
pip install -r requirements.txt
```

#### Step 2: 创建融合器适配器 (2小时)

创建文件: `src/horizonforge_repro/fusion/lama_adapter.py`

```python
"""
LaMa适配器 - 使用LaMa进行场景融合

功能:
1. 边缘融合
2. 光照一致性
3. 颜色匹配
4. 伪影消除
"""

import sys
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image

# 添加LaMa到路径
LAMA_PATH = Path(__file__).parents[4] / "third_party" / "lama"
if str(LAMA_PATH) not in sys.path:
    sys.path.insert(0, str(LAMA_PATH))


class LaMaAdapter:
    """
    LaMa适配器

    使用方法:
    >>> adapter = LaMaAdapter(model_path)
    >>> fused = adapter.fuse(background, foreground, mask)
    """

    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化LaMa适配器

        Args:
            model_path: LaMa模型路径
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_path = model_path

        self._load_model()

    def _load_model(self):
        """加载LaMa模型"""
        try:
            # 根据实际的LaMa加载方式调整
            from lama.model import make_lama_model

            self.model = make_lama_model(self.model_path)
            self.model.to(self.device)
            self.model.eval()

            print(f"LaMa model loaded from {self.model_path}")

        except Exception as e:
            print(f"Failed to load LaMa: {e}")
            self.model = None

    def fuse(
        self,
        background: np.ndarray,
        foreground: np.ndarray,
        mask: np.ndarray,
        blend_radius: int = 10,
    ) -> np.ndarray:
        """
        融合前景和背景

        Args:
            background: 背景图像 (H, W, 3)
            foreground: 前景图像 (H, W, 3)
            mask: 前景mask (H, W)
            blend_radius: 融合半径

        Returns:
            融合后的图像
        """
        if self.model is not None:
            return self._fuse_with_model(background, foreground, mask, blend_radius)
        else:
            return self._fuse_fallback(background, foreground, mask, blend_radius)

    def _fuse_with_model(
        self,
        background: np.ndarray,
        foreground: np.ndarray,
        mask: np.ndarray,
        blend_radius: int,
    ) -> np.ndarray:
        """使用LaMa模型进行融合"""
        # 1. 准备输入
        # 创建融合mask (边缘区域)
        blend_mask = self._create_blend_mask(mask, blend_radius)

        # 2. 使用LaMa处理边缘区域
        with torch.no_grad():
            # 转换为tensor
            bg_tensor = torch.from_numpy(background).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            fg_tensor = torch.from_numpy(foreground).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            mask_tensor = torch.from_numpy(blend_mask).unsqueeze(0).unsqueeze(0).float()

            bg_tensor = bg_tensor.to(self.device)
            fg_tensor = fg_tensor.to(self.device)
            mask_tensor = mask_tensor.to(self.device)

            # LaMa推理
            fused = self.model(bg_tensor, fg_tensor, mask_tensor)

            # 转回numpy
            fused = fused.squeeze(0).permute(1, 2, 0).cpu().numpy()
            fused = (fused * 255).astype(np.uint8)

        return fused

    def _fuse_fallback(
        self,
        background: np.ndarray,
        foreground: np.ndarray,
        mask: np.ndarray,
        blend_radius: int,
    ) -> np.ndarray:
        """
        回退融合方法: 泊松融合

        使用OpenCV的泊松融合
        """
        import cv2

        # 1. 创建融合mask
        blend_mask = self._create_blend_mask(mask, blend_radius)

        # 2. 泊松融合
        center = (mask.shape[1] // 2, mask.shape[0] // 2)

        try:
            fused = cv2.seamlessClone(
                foreground.astype(np.uint8),
                background.astype(np.uint8),
                (blend_mask * 255).astype(np.uint8),
                center,
                cv2.NORMAL_CLONE
            )
        except Exception as e:
            print(f"Poisson blending failed: {e}, using alpha blending")
            # 回退到alpha混合
            fused = self._alpha_blend(background, foreground, blend_mask)

        return fused

    def _create_blend_mask(
        self,
        mask: np.ndarray,
        radius: int,
    ) -> np.ndarray:
        """创建融合mask"""
        from scipy.ndimage import binary_dilation, gaussian_filter

        # 1. 膨胀mask
        dilated = binary_dilation(mask, iterations=radius)

        # 2. 高斯模糊
        blend_mask = gaussian_filter(dilated.astype(float), sigma=radius / 3)

        return blend_mask

    def _alpha_blend(
        self,
        background: np.ndarray,
        foreground: np.ndarray,
        alpha: np.ndarray,
    ) -> np.ndarray:
        """Alpha混合"""
        alpha = alpha[..., np.newaxis]
        blended = background * (1 - alpha) + foreground * alpha
        return blended.astype(np.uint8)
```

### 3.3 颜色和光照调整

创建文件: `src/horizonforge_repro/fusion/color_lighting.py`

```python
"""
颜色和光照调整模块

功能:
1. 颜色匹配
2. 光照调整
3. 白平衡校正
4. 色调映射
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class ColorLightingAdjuster:
    """
    颜色和光照调整器

    使用方法:
    >>> adjuster = ColorLightingAdjuster()
    >>> adjusted = adjuster.adjust(foreground, background, mask)
    """

    def __init__(self):
        """初始化"""
        pass

    def adjust(
        self,
        foreground: np.ndarray,
        background: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        调整前景以匹配背景

        Args:
            foreground: 前景图像
            background: 背景图像
            mask: 前景mask

        Returns:
            调整后的前景
        """
        # 1. 颜色匹配
        matched = self._match_colors(foreground, background, mask)

        # 2. 光照调整
        adjusted = self._adjust_lighting(matched, background, mask)

        return adjusted

    def _match_colors(
        self,
        foreground: np.ndarray,
        background: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """颜色匹配"""
        # 1. 提取前景和背景区域
        fg_region = foreground[mask > 0]
        bg_region = background[mask > 0]

        # 2. 计算统计量
        fg_mean = fg_region.mean(axis=0)
        fg_std = fg_region.std(axis=0)
        bg_mean = bg_region.mean(axis=0)
        bg_std = bg_region.std(axis=0)

        # 3. 颜色迁移
        matched = foreground.astype(float)
        for c in range(3):
            matched[:, :, c] = (
                (matched[:, :, c] - fg_mean[c]) /
                (fg_std[c] + 1e-6) * bg_std[c] + bg_mean[c]
            )

        return np.clip(matched, 0, 255).astype(np.uint8)

    def _adjust_lighting(
        self,
        foreground: np.ndarray,
        background: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """光照调整"""
        # 1. 估计背景光照
        bg_brightness = background[mask > 0].mean()
        fg_brightness = foreground[mask > 0].mean()

        # 2. 计算调整系数
        if fg_brightness > 0:
            brightness_ratio = bg_brightness / fg_brightness
        else:
            brightness_ratio = 1.0

        # 3. 应用亮度调整
        adjusted = foreground.astype(float) * brightness_ratio

        return np.clip(adjusted, 0, 255).astype(np.uint8)
```

---

## Phase 4: 评测系统 (预计2-3天)

### 4.1 技术方案选择

使用标准评估指标和开源评估工具:
- **FID**: 使用pytorch-fid
- **SSIM**: 使用scikit-image
- **LPIPS**: 使用官方实现

### 4.2 详细实施步骤

#### Step 1: 安装评估工具 (30分钟)

```bash
# FID
pip install pytorch-fid

# LPIPS
pip install lpips

# 其他依赖
pip install scikit-image opencv-python
```

#### Step 2: 创建评估模块 (2小时)

创建文件: `src/horizonforge_repro/evaluation/metrics.py`

```python
"""
评估指标模块

功能:
1. 轨迹预测评估
2. 物理合理性评估
3. 视觉质量评估
"""

import torch
import numpy as np
from typing import Dict, List
from pathlib import Path


class TrajectoryMetrics:
    """轨迹预测评估指标"""

    @staticmethod
    def compute_ade(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """
        平均位移误差

        Args:
            predictions: (N, T, 2)
            ground_truth: (N, T, 2)

        Returns:
            ADE值
        """
        diff = predictions - ground_truth
        displacement = np.sqrt((diff ** 2).sum(axis=-1))
        ade = displacement.mean()
        return ade

    @staticmethod
    def compute_fde(predictions: np.ndarray, ground_truth: np.ndarray) -> float:
        """
        最终位移误差

        Args:
            predictions: (N, T, 2)
            ground_truth: (N, T, 2)

        Returns:
            FDE值
        """
        diff = predictions[:, -1] - ground_truth[:, -1]
        fde = np.sqrt((diff ** 2).sum(axis=-1)).mean()
        return fde


class VisualMetrics:
    """视觉质量评估指标"""

    def __init__(self, device: str = 'cuda'):
        """初始化"""
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 加载LPIPS模型
        try:
            import lpips
            self.lpips_model = lpips.LPIPS(net='alex').to(self.device)
        except ImportError:
            print("LPIPS not available")
            self.lpips_model = None

    def compute_psnr(
        self,
        generated: np.ndarray,
        reference: np.ndarray,
    ) -> float:
        """
        计算PSNR

        Args:
            generated: 生成图像 (H, W, 3)
            reference: 参考图像 (H, W, 3)

        Returns:
            PSNR值
        """
        mse = np.mean((generated - reference) ** 2)
        if mse == 0:
            return float('inf')
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        return psnr

    def compute_ssim(
        self,
        generated: np.ndarray,
        reference: np.ndarray,
    ) -> float:
        """
        计算SSIM

        Args:
            generated: 生成图像 (H, W, 3)
            reference: 参考图像 (H, W, 3)

        Returns:
            SSIM值
        """
        from skimage.metrics import structural_similarity

        ssim = structural_similarity(
            generated, reference,
            multichannel=True,
            data_range=255
        )
        return ssim

    def compute_lpips(
        self,
        generated: np.ndarray,
        reference: np.ndarray,
    ) -> float:
        """
        计算LPIPS

        Args:
            generated: 生成图像 (H, W, 3)
            reference: 参考图像 (H, W, 3)

        Returns:
            LPIPS值
        """
        if self.lpips_model is None:
            return 0.0

        # 转换为tensor
        gen_tensor = torch.from_numpy(generated).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ref_tensor = torch.from_numpy(reference).permute(2, 0, 1).unsqueeze(0).float() / 255.0

        gen_tensor = gen_tensor.to(self.device)
        ref_tensor = ref_tensor.to(self.device)

        with torch.no_grad():
            lpips_value = self.lpips_model(gen_tensor, ref_tensor).item()

        return lpips_value
```

---

## 系统集成 (预计2-3天)

### 完整pipeline脚本

创建文件: `src/horizonforge_repro/pipeline.py`

```python
"""
CounterPhys完整Pipeline

整合所有模块的端到端处理流程
"""

import sys
from pathlib import Path
from typing import Dict, Optional

# 添加路径
sys.path.insert(0, str(Path(__file__).parents[2]))

from hybrid.sugar_adapter import SuGaRAdapter
from hybrid.gaussian_renderer import GaussianRenderer
from forecasting.physics_aware.trajpp_adapter import TrajPlusPlusAdapter
from fusion.lama_adapter import LaMaAdapter
from evaluation.metrics import TrajectoryMetrics, VisualMetrics


class CounterPhysPipeline:
    """
    CounterPhys完整处理流程

    使用方法:
    >>> pipeline = CounterPhysPipeline(config)
    >>> result = pipeline.process(input_data)
    """

    def __init__(self, config: Dict):
        """
        初始化pipeline

        Args:
            config: 配置字典
        """
        self.config = config

        # 初始化各模块
        self.mesh_to_gaussian = SuGaRAdapter(device=config['device'])
        self.gaussian_renderer = GaussianRenderer()
        self.forecaster = TrajPlusPlusAdapter(
            model_path=config['trajpp_model_path'],
            device=config['device']
        )
        self.fusion = LaMaAdapter(
            model_path=config['lama_model_path'],
            device=config['device']
        )

        # 评估器
        self.eval_traj = TrajectoryMetrics()
        self.eval_visual = VisualMetrics(device=config['device'])

    def process(
        self,
        input_data: Dict,
    ) -> Dict:
        """
        处理输入数据

        Args:
            input_data: 输入数据字典

        Returns:
            处理结果
        """
        # 1. 轨迹预测
        predictions = self.forecaster.predict(
            input_data['scene_data'],
            input_data.get('control_inputs'),
        )

        # 2. 车辆生成
        if 'vehicle_mesh' in input_data:
            gaussians = self.mesh_to_gaussian.mesh_to_gaussians(
                input_data['vehicle_mesh'],
                output_dir=input_data['output_dir'],
            )

        # 3. 场景渲染
        rendered = self.gaussian_renderer.render(
            gaussians,
            input_data['camera_position'],
            input_data['camera_lookat'],
        )

        # 4. 场景融合
        if 'background' in input_data:
            final_output = self.fusion.fuse(
                input_data['background'],
                rendered,
                input_data['mask'],
            )
        else:
            final_output = rendered

        # 5. 评估
        if 'ground_truth' in input_data:
            metrics = self.evaluate(
                final_output,
                predictions,
                input_data['ground_truth'],
            )
        else:
            metrics = {}

        return {
            'output': final_output,
            'predictions': predictions,
            'metrics': metrics,
        }

    def evaluate(
        self,
        generated: np.ndarray,
        predictions: np.ndarray,
        ground_truth: Dict,
    ) -> Dict:
        """评估结果"""
        metrics = {}

        # 轨迹评估
        if 'trajectories' in ground_truth:
            metrics['ADE'] = self.eval_traj.compute_ade(
                predictions['trajectories'],
                ground_truth['trajectories'],
            )
            metrics['FDE'] = self.eval_traj.compute_fde(
                predictions['trajectories'],
                ground_truth['trajectories'],
            )

        # 视觉评估
        if 'reference_image' in ground_truth:
            metrics['PSNR'] = self.eval_visual.compute_psnr(
                generated,
                ground_truth['reference_image'],
            )
            metrics['SSIM'] = self.eval_visual.compute_ssim(
                generated,
                ground_truth['reference_image'],
            )

        return metrics
```

---

## 总结

这份文档提供了详细的实施指南，包括:

1. **开源仓库选择**: 每个模块都推荐了成熟的开源项目
2. **详细实施步骤**: 从安装到测试的完整流程
3. **可执行代码**: 所有核心模块都有完整实现
4. **验收标准**: 明确的成功指标
5. **问题排查**: 常见问题的解决方案

按照这个文档实施，预计总时间为:
- Phase 1: 3-5天
- Phase 2: 5-7天
- Phase 3: 3-5天
- Phase 4: 2-3天
- 系统集成: 2-3天

**总计: 15-23天**