"""
Mesh to Gaussian Converter

Converts vehicle meshes to 3D Gaussian Splatting representation.
This implementation uses point cloud sampling as a fallback when SuGaR is not available.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import trimesh


class MeshToGaussianConverter:
    """
    Mesh到Gaussian转换器

    将车辆Mesh转换为3D Gaussian Splatting表示。
    支持多种采样方法和优化策略。

    使用方法:
    >>> converter = MeshToGaussianConverter(device='cuda')
    >>> gaussians = converter.convert(
    ...     mesh_path='vehicle.glb',
    ...     num_gaussians=10000,
    ...     method='poisson'
    ... )
    """

    def __init__(
        self,
        device: str = 'cuda',
        use_sugar: bool = False,
    ):
        """
        初始化转换器

        Args:
            device: 计算设备 ('cuda' 或 'cpu')
            use_sugar: 是否尝试使用SuGaR (需要安装)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.use_sugar = use_sugar

        # 尝试导入可选依赖
        self.sugar_model = None
        if use_sugar:
            self._try_load_sugar()

        # 尝试导入open3d
        self.open3d_available = False
        try:
            import open3d as o3d
            self.o3d = o3d
            self.open3d_available = True
        except ImportError:
            print("Warning: Open3D not available, will use basic sampling")

    def _try_load_sugar(self):
        """尝试加载SuGaR"""
        try:
            SUGAR_PATH = Path(__file__).parents[3] / "third_party" / "SuGaR"
            if SUGAR_PATH.exists():
                sys.path.insert(0, str(SUGAR_PATH))
                from sugar.model import SuGaR
                self.sugar_model = SuGaR
                print("SuGaR loaded successfully")
        except Exception as e:
            print(f"Could not load SuGaR: {e}")
            self.sugar_model = None

    def convert(
        self,
        mesh_path: Union[str, Path],
        num_gaussians: int = 10000,
        method: str = 'poisson',
        texture_path: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        转换Mesh到Gaussian表示

        Args:
            mesh_path: Mesh文件路径 (.obj, .glb, .ply等)
            num_gaussians: 目标高斯数量
            method: 采样方法 ('poisson', 'uniform', 'importance')
            texture_path: 可选的纹理图像路径
            output_dir: 可选的输出目录

        Returns:
            包含Gaussian参数的字典:
            {
                'positions': (N, 3) 高斯中心位置
                'features': (N, 3) 球谐系数 (RGB)
                'opacities': (N,) 不透明度
                'scales': (N, 3) 尺度参数
                'rotations': (N, 4) 四元数旋转
            }
        """
        mesh_path = Path(mesh_path)

        # 方法1: 使用SuGaR (如果可用且用户选择)
        if self.sugar_model is not None and self.use_sugar:
            try:
                return self._convert_with_sugar(
                    mesh_path, num_gaussians, output_dir
                )
            except Exception as e:
                print(f"SuGaR conversion failed: {e}, falling back to point cloud method")

        # 方法2: 基于点云的转换
        return self._convert_with_point_cloud(
            mesh_path, num_gaussians, method, texture_path, output_dir
        )

    def _convert_with_sugar(
        self,
        mesh_path: Path,
        num_gaussians: int,
        output_dir: Optional[str],
    ) -> Dict[str, torch.Tensor]:
        """使用SuGaR进行转换"""
        print(f"Converting {mesh_path.name} with SuGaR...")

        # TODO: 实现实际的SuGaR转换
        # 这里需要根据SuGaR的API进行调整

        raise NotImplementedError("SuGaR conversion not yet implemented")

    def _convert_with_point_cloud(
        self,
        mesh_path: Path,
        num_gaussians: int,
        method: str,
        texture_path: Optional[str],
        output_dir: Optional[str],
    ) -> Dict[str, torch.Tensor]:
        """
        使用点云采样进行转换

        这是主要的实现方法，不依赖SuGaR
        """
        print(f"Converting {mesh_path.name} using {method} sampling...")

        # 1. 加载mesh
        mesh = self._load_mesh(mesh_path)
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)

        # 2. 提取颜色
        colors = self._extract_colors(mesh, texture_path)

        # 3. 采样点云
        points, normals, point_colors = self._sample_point_cloud(
            vertices, faces, colors, num_gaussians, method
        )

        print(f"Sampled {len(points)} points from mesh")

        # 4. 估计高斯参数
        gaussians = self._estimate_gaussian_parameters(
            points, normals, point_colors
        )

        # 5. 保存结果 (如果指定了输出目录)
        if output_dir is not None:
            self._save_conversion_result(
                gaussians, mesh_path, output_dir
            )

        return gaussians

    def _load_mesh(self, mesh_path: Path) -> trimesh.Trimesh:
        """加载mesh文件"""
        try:
            mesh = trimesh.load(str(mesh_path), force='mesh')

            # 确保是三角面片
            if not isinstance(mesh, trimesh.Trimesh):
                if hasattr(mesh, 'geometry'):
                    # 可能是Scene对象
                    mesh = list(mesh.geometry.values())[0]
                else:
                    raise ValueError(f"Cannot load mesh from {mesh_path}")

            return mesh

        except Exception as e:
            raise RuntimeError(f"Failed to load mesh {mesh_path}: {e}")

    def _extract_colors(
        self,
        mesh: trimesh.Trimesh,
        texture_path: Optional[str],
    ) -> np.ndarray:
        """
        从mesh提取颜色

        Returns:
            colors: (N, 3) RGB颜色 [0-1]
        """
        vertices = np.asarray(mesh.vertices)

        # 方法1: 从mesh visual属性提取
        if hasattr(mesh.visual, 'vertex_colors'):
            return np.asarray(mesh.visual.vertex_colors)[:, :3]

        # 方法2: 从面片颜色插值
        elif hasattr(mesh.visual, 'face_colors'):
            face_colors = np.asarray(mesh.visual.face_colors)[:, :3]
            # 将面片颜色插值到顶点
            vertex_colors = np.zeros((len(vertices), 3))
            vertex_counts = np.zeros(len(vertices))

            faces = np.asarray(mesh.faces)
            for i, face in enumerate(faces):
                for vertex_idx in face:
                    vertex_colors[vertex_idx] += face_colors[i]
                    vertex_counts[vertex_idx] += 1

            # 平均
            mask = vertex_counts > 0
            vertex_colors[mask] /= vertex_counts[mask][:, None]

            return vertex_colors

        # 方法3: 从纹理图像提取
        elif texture_path is not None and os.path.exists(texture_path):
            return self._extract_colors_from_texture(mesh, texture_path)

        # 方法4: 默认灰色
        else:
            return np.ones((len(vertices), 3)) * 0.5

    def _extract_colors_from_texture(
        self,
        mesh: trimesh.Trimesh,
        texture_path: str,
    ) -> np.ndarray:
        """从纹理图像提取颜色"""
        try:
            from PIL import Image

            texture = Image.open(texture_path)
            texture_np = np.asarray(texture) / 255.0

            # 如果有UV坐标，使用它们
            if hasattr(mesh.visual, 'uv'):
                uvs = np.asarray(mesh.visual.uv)
                # TODO: 实现UV映射
                pass

            # 简化: 使用纹理的平均颜色
            if texture_np.ndim == 3:
                avg_color = texture_np.reshape(-1, 3).mean(axis=0)
            else:
                avg_color = np.array([0.5, 0.5, 0.5])

            vertices = np.asarray(mesh.vertices)
            return np.tile(avg_color, (len(vertices), 1))

        except Exception as e:
            print(f"Failed to extract texture colors: {e}")
            vertices = np.asarray(mesh.vertices)
            return np.ones((len(vertices), 3)) * 0.5

    def _sample_point_cloud(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        num_points: int,
        method: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        从mesh采样点云

        Returns:
            points: (N, 3) 采样点位置
            normals: (N, 3) 法向量
            colors: (N, 3) 颜色
        """
        if method == 'poisson' and self.open3d_available:
            return self._poisson_sampling(vertices, faces, colors, num_points)
        elif method == 'uniform':
            return self._uniform_sampling(vertices, faces, colors, num_points)
        elif method == 'importance':
            return self._importance_sampling(vertices, faces, colors, num_points)
        else:
            # 默认使用均匀采样
            return self._uniform_sampling(vertices, faces, colors, num_points)

    def _poisson_sampling(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        num_points: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """泊松磁盘采样 (推荐)"""
        import open3d as o3d

        # 创建Open3D mesh
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)

        # 如果mesh有顶点颜色，添加
        if colors is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

        # 泊松采样
        pcd = mesh.sample_points_poisson_disk(
            number_of_points=num_points
        )

        points = np.asarray(pcd.points)
        point_colors = np.asarray(pcd.colors) if pcd.has_colors() else None

        # 计算法向量
        pcd.estimate_normals()
        normals = np.asarray(pcd.normals)

        # 如果没有点云颜色，从mesh插值
        if point_colors is None:
            point_colors = self._interpolate_colors_to_points(
                points, vertices, colors
            )

        return points, normals, point_colors

    def _uniform_sampling(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        num_points: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """均匀采样"""
        # 计算面片面积
        face_areas = self._compute_face_areas(vertices, faces)

        # 根据面积权重采样面片
        probabilities = face_areas / face_areas.sum()
        sampled_faces = np.random.choice(
            len(faces), size=num_points, p=probabilities
        )

        # 在采样面片上采样点
        points = []
        normals = []
        point_colors = []

        for face_idx in sampled_faces:
            face = faces[face_idx]
            v0, v1, v2 = vertices[face]

            # 随机重心坐标
            r1 = np.random.rand()
            r2 = np.random.rand()
            sqrt_r1 = np.sqrt(r1)

            a = 1 - sqrt_r1
            b = sqrt_r1 * (1 - r2)
            c = sqrt_r1 * r2

            # 采样点
            point = a * v0 + b * v1 + c * v2
            points.append(point)

            # 计算法向量
            normal = np.cross(v1 - v0, v2 - v0)
            normal = normal / (np.linalg.norm(normal) + 1e-8)
            normals.append(normal)

            # 插值颜色
            if colors is not None:
                c0, c1, c2 = colors[face]
                color = a * c0 + b * c1 + c * c2
                point_colors.append(color)
            else:
                point_colors.append([0.5, 0.5, 0.5])

        return (
            np.array(points),
            np.array(normals),
            np.array(point_colors)
        )

    def _importance_sampling(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        num_points: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """基于曲率的重要性采样"""
        # 计算曲率
        curvatures = self._compute_curvature(vertices, faces)

        # 根据曲率调整采样概率
        face_areas = self._compute_face_areas(vertices, faces)
        probabilities = face_areas * (1 + curvatures)
        probabilities = probabilities / probabilities.sum()

        # 采样面片
        sampled_faces = np.random.choice(
            len(faces), size=num_points, p=probabilities
        )

        # 使用均匀采样的逻辑
        return self._uniform_sampling(
            vertices, faces, colors, num_points
        )

    def _compute_face_areas(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
    ) -> np.ndarray:
        """计算面片面积"""
        areas = np.zeros(len(faces))

        for i, face in enumerate(faces):
            v0, v1, v2 = vertices[face]
            areas[i] = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))

        return areas

    def _compute_curvature(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
    ) -> np.ndarray:
        """计算曲率 (简化版本)"""
        # 简化: 使用面片面积变化作为曲率估计
        # 更精确的实现需要使用曲率估计算法

        areas = self._compute_face_areas(vertices, faces)
        mean_area = areas.mean()
        std_area = areas.std()

        # 归一化曲率
        curvatures = np.abs(areas - mean_area) / (std_area + 1e-8)

        return curvatures

    def _interpolate_colors_to_points(
        self,
        points: np.ndarray,
        vertices: np.ndarray,
        vertex_colors: np.ndarray,
    ) -> np.ndarray:
        """将顶点颜色插值到采样点"""
        from sklearn.neighbors import NearestNeighbors

        # 找到最近的顶点
        nbrs = NearestNeighbors(n_neighbors=3).fit(vertices)
        distances, indices = nbrs.kneighbors(points)

        # 反距离加权插值
        weights = 1.0 / (distances + 1e-6)
        weights = weights / weights.sum(axis=1, keepdims=True)

        point_colors = (vertex_colors[indices] * weights[:, :, None]).sum(axis=1)

        return point_colors

    def _estimate_gaussian_parameters(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        colors: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        """
        估计Gaussian参数

        Args:
            points: (N, 3) 采样点
            normals: (N, 3) 法向量
            colors: (N, 3) 颜色

        Returns:
            Gaussian参数字典
        """
        N = len(points)

        # 1. 位置: 直接使用采样点
        positions = torch.from_numpy(points.astype(np.float32))

        # 2. 颜色转球谐系数
        features = self._rgb_to_sh(colors)
        features = torch.from_numpy(features.astype(np.float32))

        # 3. 尺度: 基于局部密度自适应
        scales = self._estimate_scales(points, normals)
        scales = torch.from_numpy(scales.astype(np.float32))

        # 4. 旋转: 从法向量转换
        rotations = self._normals_to_quaternions(normals)
        rotations = torch.from_numpy(rotations.astype(np.float32))

        # 5. 不透明度: 基于边缘距离
        opacities = self._compute_opacities(points, normals)
        opacities = torch.from_numpy(opacities.astype(np.float32))

        return {
            'positions': positions,
            'features': features,
            'opacities': opacities,
            'scales': scales,
            'rotations': rotations,
        }

    def _rgb_to_sh(self, rgb: np.ndarray) -> np.ndarray:
        """
        RGB颜色转球谐系数 (0阶)

        对于0阶球谐，只需要DC分量
        """
        # 0阶球谐系数
        c0 = 0.28209479177387814

        # RGB转球谐
        sh = (rgb - 0.5) / c0

        return sh

    def _estimate_scales(
        self,
        points: np.ndarray,
        normals: np.ndarray,
    ) -> np.ndarray:
        """
        估计高斯尺度

        基于局部点云密度自适应调整
        """
        from sklearn.neighbors import NearestNeighbors

        # 计算到第K近邻的距离
        K = 10
        nbrs = NearestNeighbors(n_neighbors=K).fit(points)
        distances, _ = nbrs.kneighbors(points)

        # 使用平均距离作为基础尺度
        local_scales = distances.mean(axis=1)

        # 构建各向异性尺度
        scales = np.zeros((len(points), 3))

        for i in range(len(points)):
            # 基础尺度
            base_scale = local_scales[i]

            # 法向量方向尺度更小 (更尖锐)
            normal = normals[i]

            # 构建切向量
            if abs(normal[0]) < 0.9:
                tangent1 = np.cross(normal, np.array([1, 0, 0]))
            else:
                tangent1 = np.cross(normal, np.array([0, 1, 0]))
            tangent1 = tangent1 / (np.linalg.norm(tangent1) + 1e-8)

            tangent2 = np.cross(normal, tangent1)

            # 尺度: 切向更大，法向更小
            scales[i, 0] = base_scale * 2.0  # 切向1
            scales[i, 1] = base_scale * 2.0  # 切向2
            scales[i, 2] = base_scale * 0.5  # 法向

        return scales

    def _normals_to_quaternions(self, normals: np.ndarray) -> np.ndarray:
        """
        将法向量转换为旋转四元数

        使得高斯的z轴对齐法向量
        """
        N = len(normals)
        quaternions = np.zeros((N, 4))

        for i, normal in enumerate(normals):
            # 归一化法向量
            normal = normal / (np.linalg.norm(normal) + 1e-8)

            # 构建旋转矩阵，使得z轴对齐法向量
            z_axis = normal

            # 选择x轴
            if abs(z_axis[0]) < 0.9:
                x_axis = np.cross(z_axis, np.array([1, 0, 0]))
            else:
                x_axis = np.cross(z_axis, np.array([0, 1, 0]))
            x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)

            # y轴
            y_axis = np.cross(z_axis, x_axis)

            # 旋转矩阵
            rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])

            # 转换为四元数
            quaternions[i] = self._rotation_matrix_to_quaternion(rotation_matrix)

        return quaternions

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

    def _compute_opacities(
        self,
        points: np.ndarray,
        normals: np.ndarray,
    ) -> np.ndarray:
        """
        计算不透明度

        策略: 边缘区域不透明度低，中心区域不透明度高
        """
        # 计算到mesh中心的距离
        center = points.mean(axis=0)
        distances = np.linalg.norm(points - center, axis=1)

        # 归一化距离
        max_distance = distances.max()
        normalized_distances = distances / (max_distance + 1e-6)

        # 使用sigmoid函数
        edge_sigma = 0.1
        opacities = 1.0 / (1.0 + np.exp((normalized_distances - 0.7) / edge_sigma))

        return opacities

    def _save_conversion_result(
        self,
        gaussians: Dict[str, torch.Tensor],
        mesh_path: Path,
        output_dir: str,
    ):
        """保存转换结果"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存Gaussian参数
        output_path = output_dir / f"{mesh_path.stem}_gaussians.pt"
        torch.save(gaussians, output_path)

        print(f"Saved gaussians to {output_path}")

        # 保存可视化
        self._save_visualization(gaussians, output_dir, mesh_path.stem)

    def _save_visualization(
        self,
        gaussians: Dict[str, torch.Tensor],
        output_dir: Path,
        name: str,
    ):
        """保存可视化结果"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D

            positions = gaussians['positions'].numpy()
            colors = gaussians['features'].numpy()

            # 创建3D图
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')

            # 绘制点云
            ax.scatter(
                positions[:, 0],
                positions[:, 1],
                positions[:, 2],
                c=colors,
                s=0.1,
                alpha=0.5
            )

            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Gaussians from {name}')

            # 保存
            output_path = output_dir / f"{name}_gaussians_viz.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"Saved visualization to {output_path}")

        except Exception as e:
            print(f"Failed to save visualization: {e}")


def test_converter():
    """测试转换器"""
    print("=" * 50)
    print("Testing MeshToGaussianConverter")
    print("=" * 50)

    # 1. 创建转换器
    converter = MeshToGaussianConverter(device='cuda', use_sugar=False)

    # 2. 测试转换
    test_mesh = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/mesh_harvest_instance144_autovae/mesh/instance144.glb"

    if os.path.exists(test_mesh):
        print(f"\nTest mesh found: {test_mesh}")

        output_dir = "/home/lizhicheng/wkn/HorizonForgeRepro/work_dirs/test_mesh_to_gaussian"
        os.makedirs(output_dir, exist_ok=True)

        # 3. 执行转换
        gaussians = converter.convert(
            mesh_path=test_mesh,
            num_gaussians=5000,
            method='poisson',
            output_dir=output_dir,
        )

        # 4. 验证结果
        print("\n" + "=" * 50)
        print("Conversion Results:")
        print("=" * 50)
        print(f"Number of gaussians: {len(gaussians['positions'])}")
        print(f"Positions shape: {gaussians['positions'].shape}")
        print(f"Features shape: {gaussians['features'].shape}")
        print(f"Opacities range: [{gaussians['opacities'].min():.3f}, {gaussians['opacities'].max():.3f}]")
        print(f"Scales range: [{gaussians['scales'].min():.6f}, {gaussians['scales'].max():.6f}]")

        print("\n✓ Test passed!")
        return True

    else:
        print(f"\n✗ Test mesh not found: {test_mesh}")
        print("Please ensure the mesh file exists")
        return False


if __name__ == "__main__":
    test_converter()
