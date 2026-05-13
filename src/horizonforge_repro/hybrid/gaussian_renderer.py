"""
Gaussian Renderer - 渲染3D Gaussian Splatting表示

功能:
1. 渲染转换后的Gaussians
2. 支持自定义相机视角
3. 多视角渲染
4. 可视化输出
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt


class GaussianRenderer:
    """
    Gaussian渲染器

    使用方法:
    >>> renderer = GaussianRenderer(resolution=(512, 512))
    >>> image = renderer.render(gaussians, camera_position, camera_lookat)
    """

    def __init__(
        self,
        resolution: Tuple[int, int] = (512, 512),
        use_rasterization: bool = False,
    ):
        """
        初始化渲染器

        Args:
            resolution: 渲染分辨率 (width, height)
            use_rasterization: 是否使用diff-gaussian-rasterization
        """
        self.resolution = resolution
        self.use_rasterization = use_rasterization
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 尝试加载diff-gaussian-rasterization
        self.rasterizer = None
        if use_rasterization:
            self._try_load_rasterizer()

    def _try_load_rasterizer(self):
        """尝试加载diff-gaussian-rasterization"""
        try:
            from diff_gaussian_rasterization import GaussianRasterizer
            self.rasterizer = GaussianRasterizer
            print("diff-gaussian-rasterization loaded successfully")
        except ImportError:
            print("diff-gaussian-rasterization not available, using fallback renderer")
            self.use_rasterization = False

    def render(
        self,
        gaussians: Dict[str, torch.Tensor],
        camera_position: np.ndarray,
        camera_lookat: np.ndarray,
        camera_up: Optional[np.ndarray] = None,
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

        # 方法1: 使用diff-gaussian-rasterization
        if self.use_rasterization and self.rasterizer is not None:
            try:
                return self._render_with_rasterization(
                    gaussians, camera_position, camera_lookat, camera_up
                )
            except Exception as e:
                print(f"Rasterization failed: {e}, using fallback")

        # 方法2: 简化渲染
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
        """
        # 准备Gaussian参数
        means3D = gaussians['positions'].to(self.device)
        scales = gaussians['scales'].to(self.device)
        rotations = gaussians['rotations'].to(self.device)
        opacities = gaussians['opacities'].to(self.device)
        sh_features = gaussians['features'].to(self.device)

        # 计算相机参数
        view_matrix = self._compute_view_matrix(
            camera_position, camera_lookat, camera_up
        )
        proj_matrix = self._compute_projection_matrix()

        # 设置渲染器
        from diff_gaussian_rasterization import GaussianRasterizationSettings

        raster_settings = GaussianRasterizationSettings(
            image_height=self.resolution[1],
            image_width=self.resolution[0],
            tanfovx=self.resolution[0] / self.resolution[1],
            tanfovy=1.0,
            bg=torch.tensor([0, 0, 0], dtype=torch.float32, device=self.device),
            scale_modifier=1.0,
            viewmatrix=view_matrix,
            projmatrix=proj_matrix @ view_matrix,
            sh_degree=0,
            campos=torch.tensor(camera_position, dtype=torch.float32, device=self.device),
            prefiltered=False,
            debug=False,
        )

        # 渲染
        rasterizer = self.rasterizer(raster_settings=raster_settings)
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
        # 提取点位置和颜色
        points = gaussians['positions'].numpy()

        # 转换颜色从球谐系数
        c0 = 0.28209479177387814
        colors = gaussians['features'].numpy() * c0 + 0.5
        colors = np.clip(colors, 0, 1)

        # 转换到相机坐标系
        camera_matrix = self._compute_view_matrix_numpy(
            camera_position, camera_lookat, np.array([0, 1, 0])
        )

        # 投影到2D
        points_homogeneous = np.concatenate([
            points, np.ones((len(points), 1))
        ], axis=1)

        points_camera = (camera_matrix @ points_homogeneous.T).T
        points_2d = points_camera[:, :2] / (points_camera[:, 2:3] + 1e-8)

        # 简单可视化
        image = np.zeros((*self.resolution[::-1], 3), dtype=np.float32)

        # 按深度排序
        depths = points_camera[:, 2]
        sorted_indices = np.argsort(depths)[::-1]

        for idx in sorted_indices:
            point = points_2d[idx]
            color = colors[idx]
            depth = depths[idx]

            # 只渲染前面的点
            if depth > 0:
                # 透视投影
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
        view_matrix = self._compute_view_matrix_numpy(
            camera_position, camera_lookat, camera_up
        )
        return torch.from_numpy(view_matrix.astype(np.float32)).to(self.device)

    def _compute_view_matrix_numpy(
        self,
        camera_position: np.ndarray,
        camera_lookat: np.ndarray,
        camera_up: np.ndarray,
    ) -> np.ndarray:
        """计算视图矩阵 (numpy版本)"""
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

        return view_matrix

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

    def render_multiview(
        self,
        gaussians: Dict[str, torch.Tensor],
        num_views: int = 4,
        radius: Optional[float] = None,
    ) -> List[np.ndarray]:
        """
        渲染多视角图像

        Args:
            gaussians: Gaussian参数
            num_views: 视角数量
            radius: 相机距离，自动计算如果为None

        Returns:
            多视角渲染图像列表
        """
        # 计算场景中心
        center = gaussians['positions'].mean(dim=0).numpy()

        if radius is None:
            # 自动计算半径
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

    def visualize_multiview(
        self,
        images: List[np.ndarray],
        save_path: str,
    ):
        """
        可视化多视角渲染结果

        Args:
            images: 多视角图像列表
            save_path: 保存路径
        """
        n_views = len(images)

        # 计算网格大小
        grid_size = int(np.ceil(np.sqrt(n_views)))

        fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
        if grid_size == 1:
            axes = np.array([axes])
        axes = axes.flat

        for i, (img, ax) in enumerate(zip(images, axes)):
            ax.imshow(img)
            ax.set_title(f'View {i+1}')
            ax.axis('off')

        # 隐藏多余的子图
        for i in range(n_views, len(axes)):
            axes[i].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved multiview visualization to {save_path}")


def test_renderer():
    """测试Gaussian渲染器"""
    print("=" * 50)
    print("Testing GaussianRenderer")
    print("=" * 50)

    # 1. 加载测试Gaussians
    gaussian_path = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/test_mesh_to_gaussian/instance144_gaussians.pt"

    try:
        gaussians = torch.load(gaussian_path)
        print(f"Loaded gaussians from {gaussian_path}")
        print(f"  Number of gaussians: {len(gaussians['positions'])}")

    except Exception as e:
        print(f"Failed to load gaussians: {e}")
        print("Creating test gaussians...")

        # 创建测试Gaussians
        num_points = 1000
        gaussians = {
            'positions': torch.randn(num_points, 3) * 0.5,
            'features': torch.rand(num_points, 3) * 0.5 + 0.25,
            'opacities': torch.ones(num_points) * 0.8,
            'scales': torch.ones(num_points, 3) * 0.05,
            'rotations': torch.nn.functional.normalize(
                torch.randn(num_points, 4), dim=-1
            ),
        }

    # 2. 创建渲染器
    renderer = GaussianRenderer(resolution=(256, 256))

    # 3. 渲染测试
    camera_pos = np.array([0, 0, 3])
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
    output_dir = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/test_gaussian_renderer"
    import os
    os.makedirs(output_dir, exist_ok=True)

    # 保存多视角可视化
    multiview_path = os.path.join(output_dir, "multiview.png")
    renderer.visualize_multiview(images, multiview_path)

    # 保存单张图像
    single_path = os.path.join(output_dir, "single_view.png")
    plt.imsave(single_path, image)
    print(f"Saved single view to {single_path}")

    print("\n✓ Test passed!")
    return True


if __name__ == "__main__":
    test_renderer()
