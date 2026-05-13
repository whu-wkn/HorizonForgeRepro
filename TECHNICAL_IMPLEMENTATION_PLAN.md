# CounterPhys 完整技术实施文档

## 项目概述

**研究目标**：在部分控制条件下，生成物理合理的多智能体驾驶场景编辑

**核心技术栈**：
- 3D场景表示：OmniRe (3D Gaussian Splatting)
- 车辆建模：Mesh表示 + Gaussian转换
- 多智能体预测：基于图神经网络的轨迹预测
- 物理约束：可微分物理层
- 场景融合：学习式无缝融合

**实施原则**：
1. 每个模块独立开发和测试
2. 提供多个技术方案供选择
3. 明确的输入输出接口
4. 可量化的验收标准

---

## 模块1: Mesh到Gaussian转换器

### 目标
将Hunyuan3D生成的车辆Mesh转换为高质量的3D Gaussian表示，实现与OmniRe场景的无缝融合。

### 技术方案选择

#### 方案A: 基于点云采样的转换（推荐用于快速原型）
**优势**：实现简单，计算效率高
**劣势**：质量相对较低，可能丢失细节

#### 方案B: 基于学习的转换（推荐用于最终版本）
**优势**：质量更高，能保持更多细节
**劣势**：需要训练数据，实现复杂度高

#### 方案C: 混合方案（推荐用于中期版本）
**优势**：平衡质量和实现难度
**劣势**：需要调试多个组件

### 详细实现规格

#### 输入规格
```python
{
    'vertices': np.ndarray,  # (N, 3) 顶点坐标
    'faces': np.ndarray,     # (M, 3) 面片索引
    'colors': np.ndarray,    # (N, 3) 顶点颜色 RGB [0-1]
    'optional': {
        'texture': np.ndarray,  # 可选纹理图像
        'normals': np.ndarray   # 可选法向量
    }
}
```

#### 输出规格
```python
{
    'positions': torch.Tensor,      # (K, 3) 高斯中心位置
    'features': torch.Tensor,       # (K, 3) 球谐系数
    'opacities': torch.Tensor,      # (K,) 不透明度
    'scales': torch.Tensor,         # (K, 3) 尺度参数
    'rotations': torch.Tensor,      # (K, 4) 四元数旋转
    'metadata': {
        'num_gaussians': int,
        'quality_score': float,
        'conversion_method': str
    }
}
```

### 实施细节

#### 步骤1: 点云采样
```python
def sample_points_from_mesh(vertices, faces, method='poisson'):
    """
    从mesh表面采样点

    Args:
        vertices: (N, 3) 顶点
        faces: (M, 3) 面片
        method: 'poisson' | 'uniform' | 'importance'

    Returns:
        points: (K, 3) 采样点
    """
    if method == 'poisson':
        # 使用泊松磁盘采样，分布更均匀
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        pcd = mesh.sample_points_poisson_disk(
            number_of_points=int(mesh.get_surface_area() * 5000)
        )
        return np.asarray(pcd.points)

    elif method == 'uniform':
        # 简单的均匀采样
        areas = compute_face_areas(vertices, faces)
        probabilities = areas / areas.sum()
        sampled_faces = np.random.choice(
            len(faces), size=10000, p=probabilities
        )
        return sample_points_from_faces(vertices, faces, sampled_faces)

    elif method == 'importance':
        # 基于曲率的重要性采样
        curvatures = compute_curvature(vertices, faces)
        # 高曲率区域采样更多点
        return curvature_based_sampling(vertices, faces, curvatures)
```

#### 步骤2: 高斯参数估计
```python
def estimate_gaussian_parameters(points, normals, colors):
    """
    估计每个点的高斯参数

    Args:
        points: (K, 3) 采样点位置
        normals: (K, 3) 法向量
        colors: (K, 3) 颜色

    Returns:
        params: 高斯参数字典
    """
    K = len(points)

    # 1. 位置：直接使用采样点
    positions = points

    # 2. 尺度：基于局部密度自适应
    scales = estimate_scales(points, normals)

    # 3. 旋转：从法向量转换为四元数
    rotations = normals_to_quaternions(normals)

    # 4. 特征：颜色转球谐系数
    features = colors_to_spherical_harmonics(colors)

    # 5. 不透明度：基于边缘距离
    opacities = compute_opacities(points, normals)

    return {
        'positions': positions,
        'scales': scales,
        'rotations': rotations,
        'features': features,
        'opacities': opacities
    }

def estimate_scales(points, normals, base_scale=0.01):
    """
    自适应估计高斯尺度

    策略：
    1. 计算局部点云密度
    2. 密度高的区域尺度小
    3. 根据法向量方向各向异性调整
    """
    from sklearn.neighbors import NearestNeighbors

    # 计算到第K近邻的距离作为局部密度估计
    K = 10
    nbrs = NearestNeighbors(n_neighbors=K).fit(points)
    distances, _ = nbrs.kneighbors(points)

    # 使用平均距离作为尺度
    local_scales = distances.mean(axis=1)

    # 各向异性调整：法向量方向尺度更小
    scales = np.zeros((len(points), 3))
    for i in range(len(points)):
        # 法向量方向
        normal = normals[i]
        tangent1 = np.cross(normal, np.array([0, 0, 1]))
        if np.linalg.norm(tangent1) < 0.1:
            tangent1 = np.cross(normal, np.array([0, 1, 0]))
        tangent1 = tangent1 / np.linalg.norm(tangent1)
        tangent2 = np.cross(normal, tangent1)

        # 构建各向异性尺度
        scale_matrix = np.eye(3)
        scale_matrix[0, 0] = local_scales[i] * 2.0  # 切向1
        scale_matrix[1, 1] = local_scales[i] * 2.0  # 切向2
        scale_matrix[2, 2] = local_scales[i] * 0.5  # 法向

        scales[i] = np.diag(scale_matrix)

    return scales

def normals_to_quaternions(normals):
    """
    将法向量转换为旋转四元数

    策略：使得高斯的z轴对齐法向量
    """
    quaternions = np.zeros((len(normals), 4))

    for i, normal in enumerate(normals):
        # 构建旋转矩阵，使得z轴对齐法向量
        z_axis = normal / np.linalg.norm(normal)

        # 选择一个合适的x轴
        if abs(z_axis[0]) < 0.9:
            x_axis = np.cross(z_axis, np.array([1, 0, 0]))
        else:
            x_axis = np.cross(z_axis, np.array([0, 1, 0]))
        x_axis = x_axis / np.linalg.norm(x_axis)

        y_axis = np.cross(z_axis, x_axis)

        # 旋转矩阵
        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])

        # 转换为四元数
        quaternions[i] = rotation_matrix_to_quaternion(rotation_matrix)

    return quaternions

def colors_to_spherical_harmonics(colors, degree=0):
    """
    将RGB颜色转换为球谐系数

    对于0阶球谐，只需要DC分量
    """
    if degree == 0:
        # 0阶球谐：SH(0,0) = 0.5 * sqrt(1/pi)
        # RGB到球谐的转换系数
        c0 = 0.28209479177387814
        sh_features = (colors - 0.5) / c0
        return sh_features
    else:
        # 高阶球谐系数（用于更复杂的光照）
        return compute_higher_order_sh(colors, degree)

def compute_opacities(points, normals, edge_sigma=0.1):
    """
    计算不透明度

    策略：
    1. 边缘区域不透明度低
    2. 中心区域不透明度高
    3. 使用sigmoid函数平滑过渡
    """
    # 计算点到mesh中心的距离
    center = points.mean(axis=0)
    distances = np.linalg.norm(points - center, axis=1)

    # 归一化距离
    max_distance = distances.max()
    normalized_distances = distances / (max_distance + 1e-6)

    # 使用sigmoid函数
    opacities = 1.0 / (1.0 + np.exp((normalized_distances - 0.7) / edge_sigma))

    return opacities
```

### 验收标准

#### 功能测试
```python
def test_mesh_to_gaussian_converter():
    # 1. 准备测试数据
    test_mesh = {
        'vertices': np.random.randn(1000, 3),
        'faces': np.random.randint(0, 1000, (2000, 3)),
        'colors': np.random.rand(1000, 3)
    }

    # 2. 转换
    converter = MeshToGaussianConverter()
    gaussians = converter.convert(test_mesh)

    # 3. 验证输出格式
    assert gaussians['positions'].shape[0] > 1000  # 应该有足够多的高斯
    assert gaussians['positions'].shape[1] == 3
    assert gaussians['features'].shape[1] == 3
    assert len(gaussians['opacities'].shape) == 1

    # 4. 验证数值范围
    assert np.all(gaussians['opacities'] >= 0) & np.all(gaussians['opacities'] <= 1)
    assert np.all(gaussians['scales'] > 0)

    # 5. 可视化检查
    visualize_gaussians(gaussians)

    return True
```

#### 质量评估
```python
def evaluate_conversion_quality(gaussians, original_mesh):
    """
    评估转换质量

    指标：
    1. 几何相似度：转换后重新渲染的mesh与原mesh的几何误差
    2. 外观相似度：颜色分布的相似度
    3. 渲染质量：实际渲染效果的主观评分
    """
    # 几何相似度
    geometry_score = compute_geometry_similarity(gaussians, original_mesh)

    # 外观相似度
    appearance_score = compute_appearance_similarity(gaussians, original_mesh)

    # 渲染质量
    rendering_score = evaluate_rendering_quality(gaussians)

    return {
        'geometry': geometry_score,
        'appearance': appearance_score,
        'rendering': rendering_score
    }
```

### 实施优先级
1. **Phase 1**：实现方案A（点云采样），建立基础管线
2. **Phase 2**：优化点云采样策略，提升质量
3. **Phase 3**：如需要，考虑实现方案B（学习式转换）

---

## 模块2: 物理感知多智能体预测器

### 目标
在给定目标车辆部分控制条件的输入下，预测周围车辆的合理响应轨迹，确保物理合理性。

### 技术方案选择

#### 方案A: 基于图神经网络的预测器（推荐）
**优势**：能显式建模车辆间交互，可解释性强
**劣势**：需要设计图结构，计算复杂度较高

#### 方案B: 基于Transformer的预测器
**优势**：可以处理可变数量的智能体，性能强
**劣势**：需要大量训练数据，黑盒模型

#### 方案C: 混合架构（图+Transformer）
**优势**：结合两者优势，既考虑交互又保持灵活性
**劣势**：实现复杂，需要仔细设计

### 详细实现规格

#### 输入规格
```python
{
    'target_vehicle': {
        'history': np.ndarray,  # (T_hist, state_dim) 历史状态
        'control': np.ndarray,  # (T_control, 2) 稀疏控制点 [x, y]
        'type': str             # 'sedan' | 'suv' | 'truck'
    },
    'neighbor_vehicles': [
        {
            'id': int,
            'history': np.ndarray,  # (T_hist, state_dim)
            'type': str,
            'initial_position': np.ndarray  # (3,) 初始位置
        }
    ],
    'scene_context': {
        'road_network': dict,    # 道路网络信息
        'traffic_rules': dict,   # 交通规则
        'weather': str,          # 天气条件
        'time_of_day': str       # 时间
    }
}
```

#### 输出规格
```python
{
    'target_future': np.ndarray,        # (T_fut, 2) 目标车辆未来轨迹
    'neighbor_responses': [
        {
            'id': int,
            'future': np.ndarray,       # (T_fut, 2) 响应轨迹
            'interaction_type': str,    # 'yield' | 'follow' | 'overtake'
            'confidence': float         # 预测置信度
        }
    ],
    'physics_metrics': {
        'collision_free': bool,
        'min_distance': float,
        'lane_compliance': float,
        'smoothness': float
    }
}
```

### 实施细节

#### 核心网络架构
```python
class PhysicsAwareForecaster(nn.Module):
    """
    物理感知的多智能体轨迹预测器

    架构：
    1. 智能体编码器：提取每个智能体的特征
    2. 交互图构建：构建智能体间的交互关系
    3. 图神经网络：建模智能体间的影响
    4. 轨迹解码器：生成未来轨迹
    5. 物理约束层：确保物理合理性
    """

    def __init__(self, config):
        super().__init__()

        # 配置参数
        self.hist_len = config['history_length']
        self.fut_len = config['future_length']
        self.state_dim = config['state_dim']
        self.hidden_dim = config['hidden_dim']
        self.num_heads = config['num_heads']
        self.num_layers = config['num_layers']

        # 1. 智能体编码器
        self.agent_encoder = AgentEncoder(
            state_dim=self.state_dim,
            hidden_dim=self.hidden_dim
        )

        # 2. 交互图构建
        self.interaction_builder = InteractionGraphBuilder(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads
        )

        # 3. 图神经网络
        self.gnn_layers = nn.ModuleList([
            GraphAttentionLayer(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads
            ) for _ in range(self.num_layers)
        ])

        # 4. 轨迹解码器
        self.trajectory_decoder = TrajectoryDecoder(
            hidden_dim=self.hidden_dim,
            fut_len=self.fut_len,
            num_heads=self.num_heads
        )

        # 5. 物理约束层
        self.physics_constraint = PhysicsConstraintLayer(config)

        # 6. 交互类型分类器
        self.interaction_classifier = InteractionTypeClassifier(
            hidden_dim=self.hidden_dim,
            num_types=3  # yield, follow, overtake
        )

    def forward(self, inputs):
        """
        前向传播

        Args:
            inputs: 输入数据字典

        Returns:
            outputs: 预测结果字典
        """
        # 1. 编码智能体状态
        agent_features = self.encode_agents(inputs)

        # 2. 构建交互图
        graph = self.build_interaction_graph(agent_features, inputs)

        # 3. 图神经网络传播
        updated_features = self.propagate_graph(graph)

        # 4. 解码轨迹
        trajectories = self.decode_trajectories(
            updated_features, inputs['target_vehicle']['control']
        )

        # 5. 应用物理约束
        constrained_trajectories, physics_metrics = self.apply_physics_constraints(
            trajectories, inputs
        )

        # 6. 分类交互类型
        interaction_types = self.classify_interactions(updated_features)

        return {
            'target_future': constrained_trajectories['target'],
            'neighbor_responses': constrained_trajectories['neighbors'],
            'interaction_types': interaction_types,
            'physics_metrics': physics_metrics
        }
```

#### 智能体编码器
```python
class AgentEncoder(nn.Module):
    """智能体状态编码器"""

    def __init__(self, state_dim, hidden_dim):
        super().__init__()

        # 位置编码
        self.position_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 速度编码
        self.velocity_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 加速度编码
        self.acceleration_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 航向角编码
        self.heading_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 类型嵌入
        self.type_embedding = nn.Embedding(4, hidden_dim)  # sedan, suv, truck, other

        # 时序融合
        self.temporal_fusion = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                batch_first=True
            ),
            num_layers=2
        )

        # 特征融合
        self.feature_fusion = nn.Linear(hidden_dim * 5, hidden_dim)

    def forward(self, agent_histories, agent_types):
        """
        编码智能体历史状态

        Args:
            agent_histories: (B, N, T, state_dim) 历史状态
            agent_types: (B, N) 智能体类型

        Returns:
            features: (B, N, hidden_dim) 编码后的特征
        """
        B, N, T, _ = agent_histories.shape

        # 提取不同模态
        positions = agent_histories[..., :2]        # (B, N, T, 2)
        velocities = agent_histories[..., 2:4]      # (B, N, T, 2)
        accelerations = agent_histories[..., 4:6]   # (B, N, T, 2)
        headings = agent_histories[..., 6:7]        # (B, N, T, 1)

        # 编码各个模态
        pos_feat = self.position_encoder(positions)    # (B, N, T, D)
        vel_feat = self.velocity_encoder(velocities)
        acc_feat = self.acceleration_encoder(accelerations)
        head_feat = self.heading_encoder(headings)

        # 时序融合
        pos_feat = self.temporal_fusion(pos_feat.transpose(1, 2)).transpose(1, 2)
        vel_feat = self.temporal_fusion(vel_feat.transpose(1, 2)).transpose(1, 2)
        acc_feat = self.temporal_fusion(acc_feat.transpose(1, 2)).transpose(1, 2)
        head_feat = self.temporal_fusion(head_feat.transpose(1, 2)).transpose(1, 2)

        # 池化为固定长度特征
        pos_feat = pos_feat.mean(dim=2)  # (B, N, D)
        vel_feat = vel_feat.mean(dim=2)
        acc_feat = acc_feat.mean(dim=2)
        head_feat = head_feat.mean(dim=2)

        # 加入类型嵌入
        type_feat = self.type_embedding(agent_types)  # (B, N, D)

        # 融合所有特征
        combined = torch.cat([pos_feat, vel_feat, acc_feat, head_feat, type_feat], dim=-1)
        features = self.feature_fusion(combined)

        return features
```

#### 交互图构建
```python
class InteractionGraphBuilder(nn.Module):
    """构建智能体间的交互图"""

    def __init__(self, hidden_dim, num_heads):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # 边特征编码器
        self.edge_encoder = nn.Sequential(
            nn.Linear(6, hidden_dim),  # 相对位置 + 相对速度
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 注意力权重计算
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, agent_features, agent_states):
        """
        构建交互图

        Args:
            agent_features: (B, N, D) 智能体特征
            agent_states: (B, N, state_dim) 智能体状态

        Returns:
            graph: 包含节点特征、边特征、邻接矩阵的图
        """
        B, N, D = agent_features.shape

        # 1. 计算相对状态（边特征）
        relative_states = self.compute_relative_states(agent_states)

        # 2. 编码边特征
        edge_features = self.edge_encoder(relative_states)  # (B, N, N, D)

        # 3. 计算注意力权重（邻接矩阵）
        attention_output, attention_weights = self.attention(
            agent_features, agent_features, agent_features
        )

        # 4. 构建图
        graph = {
            'node_features': agent_features,
            'edge_features': edge_features,
            'adjacency_matrix': attention_weights
        }

        return graph

    def compute_relative_states(self, agent_states):
        """
        计算智能体间的相对状态

        Args:
            agent_states: (B, N, state_dim)

        Returns:
            relative_states: (B, N, N, 6) 相对位置和速度
        """
        B, N, state_dim = agent_states.shape

        # 提取位置和速度
        positions = agent_states[..., :2]  # (B, N, 2)
        velocities = agent_states[..., 2:4]  # (B, N, 2)

        # 计算相对状态
        relative_pos = positions.unsqueeze(2) - positions.unsqueeze(1)  # (B, N, N, 2)
        relative_vel = velocities.unsqueeze(2) - velocities.unsqueeze(1)  # (B, N, N, 2)

        # 计算距离
        distances = torch.norm(relative_pos, dim=-1, keepdim=True)  # (B, N, N, 1)

        # 拼接所有相对信息
        relative_states = torch.cat([
            relative_pos,
            relative_vel,
            distances
        ], dim=-1)

        return relative_states
```

#### 物理约束层
```python
class PhysicsConstraintLayer(nn.Module):
    """确保预测轨迹满足物理约束"""

    def __init__(self, config):
        super().__init__()

        # 约束权重
        self.collision_weight = config.get('collision_weight', 1.0)
        self.lane_weight = config.get('lane_weight', 0.5)
        self.smoothness_weight = config.get('smoothness_weight', 0.3)

        # 安全参数
        self.safe_distance = config.get('safe_distance', 2.0)  # 米
        self.max_acceleration = config.get('max_acceleration', 3.0)  # m/s^2
        self.max_jerk = config.get('max_jerk', 2.0)  # m/s^3

    def forward(self, trajectories, scene_context):
        """
        应用物理约束

        Args:
            trajectories: (B, N, T, 2) 预测轨迹
            scene_context: 场景上下文

        Returns:
            constrained_trajectories: 约束后的轨迹
            metrics: 约束满足度指标
        """
        # 1. 碰撞避免约束
        collision_penalty, collision_free = self.check_collisions(trajectories)

        # 2. 车道约束
        lane_penalty, lane_compliance = self.check_lane_compliance(
            trajectories, scene_context
        )

        # 3. 运动学约束
        kinematics_penalty, kinematics_metrics = self.check_kinematics(trajectories)

        # 4. 如果不满足约束，调整轨迹
        if not collision_free or lane_compliance < 0.8:
            trajectories = self.adjust_trajectories(
                trajectories, collision_penalty, lane_penalty
            )

        # 计算总体指标
        metrics = {
            'collision_free': collision_free,
            'min_distance': collision_penalty,
            'lane_compliance': lane_compliance,
            'smoothness': kinematics_metrics['smoothness'],
            'total_penalty': (
                self.collision_weight * collision_penalty +
                self.lane_weight * lane_penalty +
                self.smoothness_weight * kinematics_penalty
            )
        }

        return trajectories, metrics

    def check_collisions(self, trajectories):
        """
        检查碰撞

        Args:
            trajectories: (B, N, T, 2)

        Returns:
            min_distance: 最小距离
            collision_free: 是否无碰撞
        """
        # 计算所有智能体对之间的距离
        diff = trajectories.unsqueeze(2) - trajectories.unsqueeze(1)  # (B, N, N, T, 2)
        distances = torch.norm(diff, dim=-1)  # (B, N, N, T)

        # 排除自己
        mask = torch.eye(distances.shape[1], device=distances.device).unsqueeze(0).unsqueeze(-1)
        distances = distances * (1 - mask) + mask * 999  # 自己的距离设为无穷大

        # 最小距离
        min_distance = distances.min()

        # 是否碰撞
        collision_free = min_distance > self.safe_distance

        return min_distance, collision_free

    def check_kinematics(self, trajectories):
        """
        检查运动学约束

        Args:
            trajectories: (B, N, T, 2)

        Returns:
            penalty: 约束违反惩罚
            metrics: 详细指标
        """
        # 计算加速度
        velocities = trajectories[:, :, 1:] - trajectories[:, :, :-1]  # (B, N, T-1, 2)
        accelerations = velocities[:, :, 1:] - velocities[:, :, :-1]  # (B, N, T-2, 2)
        jerks = accelerations[:, :, 1:] - accelerations[:, :, :-1]  # (B, N, T-3, 2)

        # 计算幅度
        acc_magnitudes = torch.norm(accelerations, dim=-1)
        jerk_magnitudes = torch.norm(jerks, dim=-1)

        # 检查是否超过限制
        acc_violation = torch.relu(acc_magnitudes - self.max_acceleration).mean()
        jerk_violation = torch.relu(jerk_magnitudes - self.max_jerk).mean()

        # 平滑性指标
        smoothness = 1.0 / (1.0 + acc_magnitudes.mean() + jerk_magnitudes.mean())

        penalty = acc_violation + jerk_violation

        metrics = {
            'smoothness': smoothness.item(),
            'max_acceleration': acc_magnitudes.max().item(),
            'max_jerk': jerk_magnitudes.max().item()
        }

        return penalty, metrics

    def adjust_trajectories(self, trajectories, collision_penalty, lane_penalty):
        """
        调整轨迹以满足约束

        策略：
        1. 对碰撞风险高的区域进行平滑处理
        2. 对偏离车道的轨迹进行校正
        3. 保持轨迹的平滑性
        """
        # 简化版本：对轨迹进行高斯平滑
        from scipy.ndimage import gaussian_filter1d

        adjusted_trajectories = trajectories.clone()

        for i in range(trajectories.shape[1]):  # 对每个智能体
            for j in range(trajectories.shape[0]):  # 对每个batch
                # 对x和y分别平滑
                adjusted_trajectories[j, i, :, 0] = gaussian_filter1d(
                    trajectories[j, i, :, 0].cpu().numpy(),
                    sigma=1.0
                )
                adjusted_trajectories[j, i, :, 1] = gaussian_filter1d(
                    trajectories[j, i, :, 1].cpu().numpy(),
                    sigma=1.0
                )

        return adjusted_trajectories
```

### 验收标准

#### 功能测试
```python
def test_physics_aware_forecaster():
    # 1. 准备测试数据
    test_input = {
        'target_vehicle': {
            'history': np.random.randn(20, 7),  # 20帧历史状态
            'control': np.array([[0, 0], [5, 2], [10, 5]]),  # 3个控制点
            'type': 'sedan'
        },
        'neighbor_vehicles': [
            {
                'id': i,
                'history': np.random.randn(20, 7),
                'type': 'sedan',
                'initial_position': np.random.randn(3)
            }
            for i in range(5)
        ],
        'scene_context': {
            'road_network': {},
            'traffic_rules': {},
            'weather': 'clear',
            'time_of_day': 'day'
        }
    }

    # 2. 初始化模型
    config = {
        'history_length': 20,
        'future_length': 30,
        'state_dim': 7,
        'hidden_dim': 256,
        'num_heads': 8,
        'num_layers': 6
    }
    model = PhysicsAwareForecaster(config)

    # 3. 前向传播
    outputs = model(test_input)

    # 4. 验证输出
    assert 'target_future' in outputs
    assert 'neighbor_responses' in outputs
    assert len(outputs['neighbor_responses']) == 5

    # 5. 验证物理合理性
    assert outputs['physics_metrics']['collision_free'] == True
    assert outputs['physics_metrics']['min_distance'] > 2.0

    return True
```

#### 性能评估
```python
def evaluate_forecaster(model, test_dataset):
    """
    评估预测器性能

    指标：
    1. 轨迹预测精度 (ADE, FDE)
    2. 物理合理性 (碰撞率, 车道遵守率)
    3. 交互类型分类准确率
    """
    results = []

    for sample in test_dataset:
        # 预测
        prediction = model(sample)

        # 评估
        metrics = {
            'ADE': compute_ade(prediction, sample['ground_truth']),
            'FDE': compute_fde(prediction, sample['ground_truth']),
            'collision_rate': compute_collision_rate(prediction),
            'lane_compliance': compute_lane_compliance(prediction),
            'interaction_accuracy': compute_interaction_accuracy(
                prediction['interaction_types'],
                sample['ground_truth']['interaction_types']
            )
        }

        results.append(metrics)

    # 汇总
    summary = {
        'ADE_mean': np.mean([r['ADE'] for r in results]),
        'FDE_mean': np.mean([r['FDE'] for r in results]),
        'collision_rate_mean': np.mean([r['collision_rate'] for r in results]),
        'lane_compliance_mean': np.mean([r['lane_compliance'] for r in results]),
        'interaction_accuracy_mean': np.mean([r['interaction_accuracy'] for r in results])
    }

    return summary
```

### 实施优先级
1. **Phase 1**：实现智能体编码器和基础预测网络
2. **Phase 2**：实现交互图构建和图神经网络
3. **Phase 3**：实现物理约束层
4. **Phase 4**：端到端训练和调优

---

## 模块3: 学习式场景融合器

### 目标
学习如何将新插入的车辆无缝融合到现有场景中，解决光照、阴影、边缘融合等问题。

### 技术方案选择

#### 方案A: 基于GAN的图像融合（推荐）
**优势**：生成质量高，能处理复杂光照
**劣势**：训练不稳定，需要大量数据

#### 方案B: 基于扩散模型的融合
**优势**：生成效果更好，训练相对稳定
**劣势**：推理速度慢，需要更多计算资源

#### 方案C: 基于优化的融合（推荐用于快速原型）
**优势**：不需要训练，实现简单
**劣势**：质量相对较低，速度慢

### 详细实现规格

#### 输入规格
```python
{
    'background_image': np.ndarray,     # (H, W, 3) 背景图像
    'inserted_region': np.ndarray,      # (H, W, 3) 插入车辆区域
    'mask': np.ndarray,                 # (H, W) 车辆掩码
    'depth_map': np.ndarray,            # (H, W) 深度图
    'lighting_info': {
        'sun_direction': np.ndarray,    # (3,) 太阳方向
        'ambient_light': float,         # 环境光强度
        'shadows': np.ndarray           # (H, W) 阴影图
    },
    'context': {
        'camera_params': dict,
        'scene_geometry': dict
    }
}
```

#### 输出规格
```python
{
    'fused_image': np.ndarray,          # (H, W, 3) 融合后图像
    'alpha_mask': np.ndarray,           # (H, W) 融合权重
    'adjustments': {
        'color_correction': np.ndarray, # 颜色校正系数
        'lighting_adjustment': np.ndarray,  # 光照调整
        'edge_blending': np.ndarray     # 边缘融合权重
    }
}
```

### 实施细节

#### 方案C: 基于优化的融合（快速实现）
```python
class OptimizationBasedFusion:
    """
    基于优化的图像融合

    策略：
    1. 颜色匹配：调整插入车辆的颜色以匹配背景
    2. 光照调整：根据场景光照调整车辆亮度
    3. 边缘融合：在边缘区域进行alpha混合
    4. 阴影生成：为车辆生成合理的阴影
    """

    def __init__(self):
        self.color_matcher = ColorMatcher()
        self.lighting_adjuster = LightingAdjuster()
        self.edge_blender = EdgeBlender()
        self.shadow_generator = ShadowGenerator()

    def fuse(self, inputs):
        """
        执行融合

        Args:
            inputs: 输入数据字典

        Returns:
            outputs: 融合结果字典
        """
        # 1. 颜色匹配
        color_corrected = self.color_matcher.match(
            inputs['inserted_region'],
            inputs['background_image'],
            inputs['mask']
        )

        # 2. 光照调整
        lighting_adjusted = self.lighting_adjuster.adjust(
            color_corrected,
            inputs['background_image'],
            inputs['lighting_info']
        )

        # 3. 生成阴影
        shadows = self.shadow_generator.generate(
            lighting_adjusted,
            inputs['mask'],
            inputs['lighting_info']
        )

        # 4. 应用阴影
        with_shadows = self.apply_shadows(lighting_adjusted, shadows)

        # 5. 边缘融合
        fused, alpha_mask = self.edge_blender.blend(
            inputs['background_image'],
            with_shadows,
            inputs['mask']
        )

        return {
            'fused_image': fused,
            'alpha_mask': alpha_mask,
            'adjustments': {
                'color_correction': color_corrected,
                'lighting_adjustment': lighting_adjusted,
                'edge_blending': alpha_mask
            }
        }


class ColorMatcher:
    """颜色匹配器"""

    def match(self, source, target, mask):
        """
        匹配源图像到目标图像的颜色分布

        策略：直方图匹配 + 颜色迁移
        """
        # 提取mask区域
        source_region = source[mask > 0]
        target_region = target[mask > 0]

        # 计算颜色统计
        source_mean = source_region.mean(axis=0)
        source_std = source_region.std(axis=0)
        target_mean = target_region.mean(axis=0)
        target_std = target_region.std(axis=0)

        # 颜色迁移
        matched = (source - source_mean) / (source_std + 1e-6)
        matched = matched * target_std + target_mean

        # 限制范围
        matched = np.clip(matched, 0, 255)

        # 应用到整个源图像
        result = source.copy()
        result[mask > 0] = matched[mask > 0]

        return result


class LightingAdjuster:
    """光照调整器"""

    def adjust(self, source, background, lighting_info):
        """
        根据场景光照调整源图像

        策略：
        1. 估计背景的光照条件
        2. 调整源图像的亮度和对比度
        3. 添加环境光效果
        """
        # 1. 估计背景光照
        bg_brightness = background.mean()
        bg_contrast = background.std()

        # 2. 计算调整系数
        source_brightness = source.mean()
        brightness_ratio = bg_brightness / (source_brightness + 1e-6)

        # 3. 应用亮度调整
        adjusted = source * brightness_ratio

        # 4. 添加环境光效果
        ambient_intensity = lighting_info['ambient_light']
        adjusted = adjusted * (1 - ambient_intensity) + \
                   background.mean() * ambient_intensity

        # 5. 限制范围
        adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)

        return adjusted


class EdgeBlender:
    """边缘混合器"""

    def blend(self, background, foreground, mask):
        """
        在边缘区域进行alpha混合

        策略：
        1. 计算mask的梯度作为边缘
        2. 生成平滑的alpha权重
        3. 执行alpha混合
        """
        # 1. 计算边缘
        from scipy.ndimage import sobel
        edge_x = sobel(mask, axis=0)
        edge_y = sobel(mask, axis=1)
        edge_magnitude = np.sqrt(edge_x**2 + edge_y**2)

        # 2. 生成alpha权重
        alpha = self.generate_alpha_weights(mask, edge_magnitude)

        # 3. 执行混合
        fused = background * (1 - alpha[..., None]) + foreground * alpha[..., None]

        return fused.astype(np.uint8), alpha

    def generate_alpha_weights(self, mask, edge_magnitude, sigma=2.0):
        """
        生成alpha权重

        策略：
        1. 中心区域alpha=1
        2. 边缘区域平滑过渡
        3. 外部区域alpha=0
        """
        # 1. 基础alpha
        alpha = mask.copy().astype(float)

        # 2. 边缘软化
        from scipy.ndimage import gaussian_filter
        soft_alpha = gaussian_filter(alpha, sigma=sigma)

        # 3. 结合边缘信息
        edge_weight = np.clip(edge_magnitude / edge_magnitude.max(), 0, 1)
        final_alpha = soft_alpha * (1 - edge_weight * 0.5)

        return final_alpha


class ShadowGenerator:
    """阴影生成器"""

    def generate(self, foreground, mask, lighting_info):
        """
        为前景生成阴影

        策略：
        1. 根据光源方向确定阴影位置
        2. 生成软阴影
        3. 调整阴影强度
        """
        # 1. 确定阴影偏移
        sun_direction = lighting_info['sun_direction']
        shadow_offset = self.compute_shadow_offset(sun_direction)

        # 2. 生成阴影mask
        shadow_mask = self.create_shadow_mask(mask, shadow_offset)

        # 3. 调整阴影强度
        shadow_intensity = 0.3  # 可根据光照强度调整
        shadow = shadow_mask * shadow_intensity

        return shadow

    def compute_shadow_offset(self, sun_direction):
        """
        根据太阳方向计算阴影偏移

        简化版本：假设地面是平的
        """
        # 水平方向的偏移
        horizontal_offset = -sun_direction[0] / sun_direction[1] * 0.5  # 假设车辆高度0.5m

        return np.array([horizontal_offset, 0])

    def create_shadow_mask(self, object_mask, offset):
        """
        创建阴影mask

        简化版本：直接偏移object mask
        """
        from scipy.ndimage import shift

        # 偏移mask
        shadow_mask = shift(object_mask, offset, order=0)

        # 简单的模糊效果
        from scipy.ndimage import gaussian_filter
        shadow_mask = gaussian_filter(shadow_mask, sigma=3)

        return shadow_mask
```

#### 方案A: 基于GAN的融合（高质量版本）
```python
class GANBasedFusion(nn.Module):
    """
    基于GAN的图像融合网络

    架构：
    1. Generator: U-Net架构的融合网络
    2. Discriminator: 判断融合结果的真假
    3. Perceptual Loss: 使用预训练网络提取特征
    """

    def __init__(self):
        super().__init__()

        # 生成器
        self.generator = UNetFusionGenerator()

        # 判别器
        self.discriminator = FusionDiscriminator()

        # 感知损失网络
        self.perceptual_net = torchvision.models.vgg16(pretrained=True)

    def forward(self, inputs):
        """
        前向传播

        Args:
            inputs: 输入字典

        Returns:
            fused_image: 融合后的图像
        """
        return self.generator(inputs)


class UNetFusionGenerator(nn.Module):
    """U-Net架构的融合生成器"""

    def __init__(self, in_channels=6, out_channels=3):
        super().__init__()

        # 编码器
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        self.encoder4 = self.conv_block(256, 512)

        # 瓶颈层
        self.bottleneck = self.conv_block(512, 1024)

        # 解码器
        self.decoder4 = self.up_block(1024, 512)
        self.decoder3 = self.up_block(512, 256)
        self.decoder2 = self.up_block(256, 128)
        self.decoder1 = self.up_block(128, 64)

        # 输出层
        self.output = nn.Sequential(
            nn.Conv2d(64, out_channels, 1),
            nn.Tanh()
        )

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, background, foreground, mask):
        # 编码器
        e1 = self.encoder1(torch.cat([background, foreground, mask], dim=1))
        e2 = self.encoder2(F.max_pool2d(e1, 2))
        e3 = self.encoder3(F.max_pool2d(e2, 2))
        e4 = self.encoder4(F.max_pool2d(e3, 2))

        # 瓶颈
        b = self.bottleneck(F.max_pool2d(e4, 2))

        # 解码器（带跳跃连接）
        d4 = self.decoder4(b) + e4
        d3 = self.decoder3(d4) + e3
        d2 = self.decoder2(d3) + e2
        d1 = self.decoder1(d2) + e1

        # 输出
        output = self.output(d1)

        return output


class FusionDiscriminator(nn.Module):
    """融合判别器"""

    def __init__(self, in_channels=3):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, 4, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
```

### 验收标准

#### 视觉质量评估
```python
def evaluate_fusion_quality(fused_image, ground_truth):
    """
    评估融合质量

    指标：
    1. PSNR: 峰值信噪比
    2. SSIM: 结构相似性
    3. LPIPS: 感知相似性
    4. 人工评分: 主观质量
    """
    # PSNR
    mse = np.mean((fused_image - ground_truth) ** 2)
    psnr = 20 * np.log10(255.0 / np.sqrt(mse))

    # SSIM
    from skimage.metrics import structural_similarity as ssim
    ssim_value = ssim(fused_image, ground_truth,
                     multichannel=True, data_range=255)

    # LPIPS (需要预训练模型)
    lpips_value = compute_lpips(fused_image, ground_truth)

    return {
        'PSNR': psnr,
        'SSIM': ssim_value,
        'LPIPS': lpips_value
    }
```

### 实施优先级
1. **Phase 1**：实现方案C（基于优化的融合），建立基础
2. **Phase 2**：优化颜色匹配和光照调整算法
3. **Phase 3**：如需要，考虑实现方案A（基于GAN的融合）

---

## 模块4: 评测基准系统

### 目标
建立标准化的评测协议，用于评估整个系统的性能。

### 评测维度

#### 1. 轨迹预测质量
```python
class TrajectoryEvaluator:
    """轨迹预测评测器"""

    def __init__(self):
        self.metrics = {
            'ADE': self.compute_ade,
            'FDE': self.compute_fde,
            'collision_rate': self.compute_collision_rate,
            'lane_compliance': self.compute_lane_compliance,
            'smoothness': self.compute_smoothness
        }

    def compute_ade(self, predictions, ground_truth):
        """
        平均位移误差 (Average Displacement Error)

        Args:
            predictions: (N, T, 2) 预测轨迹
            ground_truth: (N, T, 2) 真实轨迹

        Returns:
            ade: 平均位移误差
        """
        diff = predictions - ground_truth
        displacement = np.sqrt((diff ** 2).sum(axis=-1))
        ade = displacement.mean()
        return ade

    def compute_fde(self, predictions, ground_truth):
        """
        最终位移误差 (Final Displacement Error)

        只看轨迹最后一点的误差
        """
        diff = predictions[:, -1] - ground_truth[:, -1]
        fde = np.sqrt((diff ** 2).sum(axis=-1)).mean()
        return fde

    def compute_collision_rate(self, predictions):
        """
        碰撞率

        计算预测轨迹中发生碰撞的比例
        """
        num_collisions = 0
        num_pairs = 0

        for i in range(len(predictions)):
            for j in range(i + 1, len(predictions)):
                # 计算两车之间的最小距离
                min_dist = self.compute_min_distance(predictions[i], predictions[j])
                if min_dist < 2.0:  # 安全距离阈值
                    num_collisions += 1
                num_pairs += 1

        collision_rate = num_collisions / max(num_pairs, 1)
        return collision_rate

    def compute_lane_compliance(self, predictions, lane_info):
        """
        车道遵守率

        计算预测轨迹中遵守车道的比例
        """
        compliant_points = 0
        total_points = 0

        for trajectory in predictions:
            for point in trajectory:
                if self.is_in_lane(point, lane_info):
                    compliant_points += 1
                total_points += 1

        return compliant_points / total_points

    def compute_smoothness(self, predictions):
        """
        平滑性

        计算轨迹的加速度和jerk
        """
        smoothness_scores = []

        for trajectory in predictions:
            # 计算加速度
            velocities = np.diff(trajectory, axis=0)
            accelerations = np.diff(velocities, axis=0)
            jerks = np.diff(accelerations, axis=0)

            # 平滑性 = 1 / (1 + mean(|acceleration|) + mean(|jerk|))
            smoothness = 1.0 / (1.0 + np.abs(accelerations).mean() + np.abs(jerks).mean())
            smoothness_scores.append(smoothness)

        return np.mean(smoothness_scores)
```

#### 2. 物理合理性评测
```python
class PhysicsEvaluator:
    """物理合理性评测器"""

    def __init__(self):
        self.metrics = {
            'grounding_consistency': self.evaluate_grounding,
            'depth_ordering': self.evaluate_depth_ordering,
            'shadow_consistency': self.evaluate_shadow_consistency,
            'collision_avoidance': self.evaluate_collision_avoidance
        }

    def evaluate_grounding(self, rendered_output, road_geometry):
        """
        接地一致性评估

        检查车辆是否正确地停在路上
        """
        # 提取车辆底部位置
        vehicle_bottom = self.extract_vehicle_bottom(rendered_output)

        # 计算到路面的距离
        distances = []
        for point in vehicle_bottom:
            road_height = self.get_road_height(point, road_geometry)
            distance = abs(point[2] - road_height)
            distances.append(distance)

        # 接地分数：距离越小分数越高
        grounding_score = 1.0 / (1.0 + np.mean(distances))
        return grounding_score

    def evaluate_depth_ordering(self, rendered_output):
        """
        深度排序正确性评估

        检查物体之间的遮挡关系是否正确
        """
        # 提取深度图
        depth_map = self.extract_depth_map(rendered_output)

        # 检查遮挡边界的深度排序
        edges = self.detect_occlusion_edges(rendered_output)

        correct_orderings = 0
        total_orderings = 0

        for edge in edges:
            if self.check_depth_order(depth_map, edge):
                correct_orderings += 1
            total_orderings += 1

        return correct_orderings / total_orderings

    def evaluate_shadow_consistency(self, rendered_output, lighting_info):
        """
        阴影一致性评估

        检查阴影方向和强度是否与光源一致
        """
        # 提取阴影区域
        shadow_regions = self.detect_shadows(rendered_output)

        # 提取车辆位置
        vehicle_positions = self.extract_vehicle_positions(rendered_output)

        # 检查阴影方向
        shadow_directions = []
        for shadow in shadow_regions:
            for vehicle in vehicle_positions:
                direction = self.compute_shadow_direction(shadow, vehicle)
                shadow_directions.append(direction)

        # 与光源方向比较
        expected_direction = lighting_info['sun_direction'][:2]
        direction_errors = [
            np.linalg.norm(direction - expected_direction)
            for direction in shadow_directions
        ]

        # 一致性分数：误差越小分数越高
        consistency_score = 1.0 / (1.0 + np.mean(direction_errors))
        return consistency_score
```

#### 3. 视觉质量评测
```python
class VisualQualityEvaluator:
    """视觉质量评测器"""

    def __init__(self):
        self.metrics = {
            'FID': self.compute_fid,
            'FVD': self.compute_fvd,
            'temporal_consistency': self.compute_temporal_consistency,
            'perceptual_quality': self.compute_perceptual_quality
        }

    def compute_fid(self, generated_videos, real_videos):
        """
        Fréchet Inception Distance

        使用预训练的Inception网络计算特征距离
        """
        import torch
        from torchvision.models import inception_v3

        # 加载Inception网络
        inception = inception_v3(pretrained=True, transform_input=False)
        inception.eval()

        # 提取特征
        generated_features = self.extract_features(generated_videos, inception)
        real_features = self.extract_features(real_videos, inception)

        # 计算FID
        fid = self.compute_frechet_distance(generated_features, real_features)
        return fid

    def compute_fvd(self, generated_videos, real_videos):
        """
        Fréchet Video Distance

        类似FID，但使用3D CNN提取时空特征
        """
        # 简化版本：使用I3D模型
        # 实际实现需要加载预训练的I3D模型
        pass

    def compute_temporal_consistency(self, video):
        """
        时序一致性

        计算相邻帧之间的差异
        """
        differences = []
        for i in range(len(video) - 1):
            diff = np.abs(video[i+1] - video[i]).mean()
            differences.append(diff)

        # 一致性分数：差异越小分数越高
        consistency = 1.0 / (1.0 + np.mean(differences))
        return consistency

    def compute_perceptual_quality(self, generated, reference):
        """
        感知质量

        使用LPIPS等感知指标
        """
        # 需要预训练的感知模型
        pass
```

### 验收标准

#### 系统级评测
```python
class SystemEvaluator:
    """系统级评测"""

    def __init__(self, benchmark_dir):
        self.benchmark_dir = benchmark_dir
        self.test_scenes = self.load_test_scenes()

        # 初始化各个评测器
        self.trajectory_evaluator = TrajectoryEvaluator()
        self.physics_evaluator = PhysicsEvaluator()
        self.visual_evaluator = VisualQualityEvaluator()

    def evaluate_full_system(self, model):
        """
        评测完整系统

        Returns:
            results: 完整的评测结果
        """
        all_results = []

        for scene in self.test_scenes:
            # 1. 运行系统
            output = model.process_scene(scene)

            # 2. 评测各个维度
            trajectory_metrics = self.trajectory_evaluator.evaluate(
                output['trajectories'],
                scene['ground_truth']
            )

            physics_metrics = self.physics_evaluator.evaluate(
                output['rendered_video'],
                scene['context']
            )

            visual_metrics = self.visual_evaluator.evaluate(
                output['rendered_video'],
                scene['real_video']
            )

            # 3. 记录结果
            scene_results = {
                'scene_id': scene['id'],
                'trajectory': trajectory_metrics,
                'physics': physics_metrics,
                'visual': visual_metrics
            }

            all_results.append(scene_results)

        # 4. 汇总统计
        summary = self.compute_summary(all_results)

        return {
            'per_scene': all_results,
            'summary': summary
        }

    def compute_summary(self, all_results):
        """计算汇总统计"""
        summary = {}

        # 对每个指标计算均值和标准差
        for metric_category in ['trajectory', 'physics', 'visual']:
            category_results = [r[metric_category] for r in all_results]

            category_summary = {}
            for metric_name in category_results[0].keys():
                values = [r[metric_name] for r in category_results]
                category_summary[f'{metric_name}_mean'] = np.mean(values)
                category_summary[f'{metric_name}_std'] = np.std(values)

            summary[metric_category] = category_summary

        return summary
```

### 实施优先级
1. **Phase 1**：实现轨迹预测质量评测
2. **Phase 2**：实现物理合理性评测
3. **Phase 3**：实现视觉质量评测
4. **Phase 4**：集成所有评测器，建立基准测试

---

## 完整系统集成

### 系统架构
```python
class CounterPhysSystem:
    """
    CounterPhys完整系统

    架构：
    1. 输入解析：解析用户输入（稀疏控制点、语言指令等）
    2. 场景加载：加载OmniRe重建的场景
    3. 轨迹预测：预测所有车辆的未来轨迹
    4. 车辆生成：生成/加载车辆模型
    5. 场景编辑：编辑场景中的车辆
    6. 渲染融合：渲染并融合编辑后的场景
    7. 质量优化：优化最终输出质量
    """

    def __init__(self, config):
        # 1. 初始化各个模块
        self.scene_loader = OmniReSceneLoader(config['scene'])
        self.forecaster = PhysicsAwareForecaster(config['forecasting'])
        self.mesh_generator = VehicleMeshGenerator(config['mesh_generation'])
        self.gaussian_converter = MeshToGaussianConverter(config['gaussian_conversion'])
        self.scene_editor = HybridSceneEditor(config['editing'])
        self.renderer = HybridRenderer(config['rendering'])
        self.fusion_optimizer = SceneFusionOptimizer(config['fusion'])

        # 2. 加载预训练模型
        self.load_pretrained_models()

    def process_sparse_control_input(self, sparse_control):
        """
        处理稀疏控制输入

        Args:
            sparse_control: {
                'target_vehicle': int,  # 目标车辆ID
                'waypoints': np.ndarray,  # 稀疏控制点
                'constraints': dict  # 额外约束
            }

        Returns:
            edited_video: 编辑后的视频
        """
        # 1. 加载场景
        scene = self.scene_loader.load_scene()

        # 2. 提取当前状态
        current_states = self.extract_current_states(scene, sparse_control)

        # 3. 轨迹预测
        predictions = self.forecaster.predict(
            current_states,
            sparse_control['waypoints']
        )

        # 4. 生成/获取车辆模型
        if 'new_vehicle' in sparse_control:
            vehicle_mesh = self.mesh_generator.generate(
                sparse_control['new_vehicle']['type'],
                sparse_control['new_vehicle']['appearance']
            )
        else:
            vehicle_mesh = None  # 编辑现有车辆

        # 5. 场景编辑
        edited_scene = self.scene_editor.edit_scene(
            scene,
            predictions,
            vehicle_mesh
        )

        # 6. 渲染
        rendered_frames = self.renderer.render_scene(edited_scene)

        # 7. 融合优化
        final_video = self.fusion_optimizer.optimize(rendered_frames)

        return final_video

    def process_language_input(self, language_instruction):
        """
        处理语言指令输入

        Args:
            language_instruction: str, 如"在左侧插入一辆白色轿车，直行"

        Returns:
            edited_video: 编辑后的视频
        """
        # 1. 解析语言指令
        parsed_control = self.parse_language_instruction(language_instruction)

        # 2. 转换为稀疏控制
        sparse_control = self.language_to_sparse_control(parsed_control)

        # 3. 处理稀疏控制
        return self.process_sparse_control_input(sparse_control)
```

### 端到端工作流程
```python
def end_to_end_pipeline(
    scene_path: str,
    control_input: dict,
    output_path: str
):
    """
    端到端处理流程

    Args:
        scene_path: 场景路径
        control_input: 控制输入（稀疏控制点或语言指令）
        output_path: 输出路径
    """
    # 1. 初始化系统
    config = load_config('config.yaml')
    system = CounterPhysSystem(config)

    # 2. 处理输入
    if 'waypoints' in control_input:
        output_video = system.process_sparse_control_input(control_input)
    elif 'instruction' in control_input:
        output_video = system.process_language_input(control_input)
    else:
        raise ValueError("Unsupported control input type")

    # 3. 保存结果
    save_video(output_video, output_path)

    # 4. 生成可视化
    generate_visualization(system, output_path)

    return output_video
```

---

## 实施时间表

### Month 1: 基础模块实现
- Week 1-2: Mesh到Gaussian转换器
- Week 3-4: 物理感知预测器（基础版本）

### Month 2: 核心算法完善
- Week 5-6: 物理感知预测器（完整版本）
- Week 7-8: 场景融合器

### Month 3: 系统集成与优化
- Week 9-10: 完整系统集成
- Week 11-12: 性能优化和调试

### Month 4: 评测与实验
- Week 13-14: 评测基准实现
- Week 15-16: 完整实验运行

---

## 技术选择总结

### 推荐技术栈（用于最终版本）
1. **Mesh到Gaussian转换**: 方案B（学习式转换）
2. **多智能体预测**: 方案A（基于图神经网络）
3. **场景融合**: 方案A（基于GAN的融合）

### 备选技术栈（用于快速原型）
1. **Mesh到Gaussian转换**: 方案A（点云采样）
2. **多智能体预测**: 方案B（基于Transformer）
3. **场景融合**: 方案C（基于优化）

### 实施建议
1. 先用备选技术栈快速建立原型
2. 验证整体架构可行性
3. 逐步替换为推荐技术栈
4. 持续迭代优化

---

## 验收标准总结

### 模块级验收
1. **Mesh到Gaussian转换器**:
   - 转换后渲染质量PSNR > 25dB
   - 转换时间 < 5秒/车辆
   - 内存占用 < 2GB

2. **物理感知预测器**:
   - ADE < 2.0米
   - FDE < 4.0米
   - 碰撞率 < 5%
   - 车道遵守率 > 90%

3. **场景融合器**:
   - 融合后PSNR > 28dB
   - SSIM > 0.85
   - LPIPS < 0.3

### 系统级验收
1. **端到端性能**:
   - 完整处理时间 < 30秒/场景
   - 总体内存占用 < 8GB

2. **输出质量**:
   - 主观质量评分 > 4.0/5.0
   - 物理合理性评分 > 4.0/5.0

3. **鲁棒性**:
   - 10个测试场景成功率 > 90%
   - 边界情况处理良好

---

这份文档提供了完整的技术实施路线图，包括多个技术方案选择和详细的实现规格。根据你的实施模型能力，可以选择合适的方案进行实施。建议从备选技术栈开始，建立基础原型后逐步优化。