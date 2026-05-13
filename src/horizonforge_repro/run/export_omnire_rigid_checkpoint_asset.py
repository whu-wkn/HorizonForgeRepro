import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _sh0_to_rgb(sh_dc: torch.Tensor) -> torch.Tensor:
    c0 = 0.28209479177387814
    return torch.clamp(sh_dc * c0 + 0.5, 0.0, 1.0)


def _save_point_cloud_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        rgb255 = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8)
        for p, c in zip(points, rgb255):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def _render_points_multiview(
    out_path: Path,
    points: np.ndarray,
    colors: np.ndarray,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    pts = points.astype(np.float64)
    ctr = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    pts = pts - ctr
    scale = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), float(np.ptp(pts[:, 2])), 1e-6)
    pts = pts / scale
    cols = np.clip(colors.astype(np.float64), 0.0, 1.0)

    views = [
        ("iso", 24, -58),
        ("front", 10, -90),
        ("side", 10, 0),
        ("top", 85, -90),
    ]

    fig = plt.figure(figsize=(10, 8), dpi=160)
    fig.suptitle(title, fontsize=12)
    for i, (name, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            c=cols,
            s=1.2,
            depthshade=False,
            linewidths=0.0,
        )
        lim = 0.7
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.92, wspace=0.02, hspace=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", transparent=False)
    plt.close(fig)


def _render_mesh_multiview(
    out_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    solid_color: tuple[float, float, float],
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    verts = vertices.astype(np.float64)
    verts = verts - ((verts.min(axis=0) + verts.max(axis=0)) / 2.0)
    scale = max(float(np.ptp(verts[:, 0])), float(np.ptp(verts[:, 1])), float(np.ptp(verts[:, 2])), 1e-6)
    verts = verts / scale
    tri = verts[faces]

    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([0.35, -0.55, 0.76], dtype=np.float64)
    light /= np.linalg.norm(light)
    shade = np.clip((normals @ light) * 0.55 + 0.45, 0.22, 0.95)
    base = np.array(solid_color, dtype=np.float64)
    face_colors = np.clip(shade[:, None] * base[None, :], 0.0, 1.0)

    views = [
        ("iso", 24, -58),
        ("front", 10, -90),
        ("side", 10, 0),
        ("top", 85, -90),
    ]
    fig = plt.figure(figsize=(10, 8), dpi=160)
    fig.suptitle(title, fontsize=12)
    for i, (name, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        poly = Poly3DCollection(tri, facecolors=face_colors, linewidths=0.0, antialiased=False)
        ax.add_collection3d(poly)
        lim = 0.7
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.92, wspace=0.02, hspace=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", transparent=False)
    plt.close(fig)


def _render_colored_mesh_multiview(
    out_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    verts = vertices.astype(np.float64)
    verts = verts - ((verts.min(axis=0) + verts.max(axis=0)) / 2.0)
    scale = max(float(np.ptp(verts[:, 0])), float(np.ptp(verts[:, 1])), float(np.ptp(verts[:, 2])), 1e-6)
    verts = verts / scale
    tri = verts[faces]

    cols = np.clip(vertex_colors.astype(np.float64), 0.0, 1.0)
    face_base = cols[faces].mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([0.35, -0.55, 0.76], dtype=np.float64)
    light /= np.linalg.norm(light)
    shade = np.clip((normals @ light) * 0.55 + 0.45, 0.22, 0.95)
    face_colors = np.clip(shade[:, None] * face_base, 0.0, 1.0)

    views = [
        ("iso", 24, -58),
        ("front", 10, -90),
        ("side", 10, 0),
        ("top", 85, -90),
    ]
    fig = plt.figure(figsize=(10, 8), dpi=160)
    fig.suptitle(title, fontsize=12)
    for i, (name, elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        poly = Poly3DCollection(tri, facecolors=face_colors, linewidths=0.0, antialiased=False)
        ax.add_collection3d(poly)
        lim = 0.7
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, fontsize=9)
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.92, wspace=0.02, hspace=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", transparent=False)
    plt.close(fig)


def _build_alpha_shape(points: np.ndarray, colors: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=max(alpha * 0.25, 0.01))
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices).copy()
    faces = np.asarray(mesh.triangles).copy()
    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError("alpha shape mesh is empty")
    return verts, faces


def _save_mesh_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, color_rgb: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        r, g, b = color_rgb
        for p in vertices:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r} {g} {b}\n")
        for tri in faces:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")


def _nearest_vertex_colors(vertices: np.ndarray, points: np.ndarray, colors: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(points.astype(np.float64))
        _, nn = tree.query(vertices.astype(np.float64), k=1)
    except Exception:
        diff = vertices[:, None, :] - points[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        nn = np.argmin(dist2, axis=1)
    return np.clip(colors[nn], 0.0, 1.0)


def _save_colored_mesh_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb255 = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8)
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for p, c in zip(vertices, rgb255):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        for tri in faces:
            f.write(f"3 {int(tri[0])} {int(tri[1])} {int(tri[2])}\n")


def _save_colored_mesh_glb(path: Path, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray) -> None:
    import trimesh

    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.concatenate(
        [
            np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8),
            np.full((len(colors), 1), 255, dtype=np.uint8),
        ],
        axis=1,
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=rgba, process=False)
    mesh.export(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export one trained OmniRe RigidNodes instance as local Gaussian asset.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--instance_model_id", type=int, required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--opacity_thresh", type=float, default=0.03)
    parser.add_argument("--alpha_shape_ratio", type=float, default=0.14)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or f"rigid_{args.instance_model_id:03d}"

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    rigid = ckpt["models"]["RigidNodes"]
    point_ids = rigid["points_ids"][:, 0]
    mask = point_ids == int(args.instance_model_id)
    count = int(mask.sum().item())
    if count <= 0:
        raise RuntimeError(f"No points found for RigidNodes instance {args.instance_model_id}")

    means = rigid["_means"][mask].cpu()
    colors = _sh0_to_rgb(rigid["_features_dc"][mask]).cpu()
    opacities = torch.sigmoid(rigid["_opacities"][mask]).cpu()
    scales = torch.exp(rigid["_scales"][mask]).cpu()

    means_np = means.numpy()
    colors_np = colors.numpy()
    opacities_np = opacities.numpy()
    scales_np = scales.numpy()

    npz_path = out_dir / f"{prefix}_gaussian_local.npz"
    np.savez_compressed(
        npz_path,
        positions=means_np,
        colors=colors_np,
        opacities=opacities_np,
        scales=scales_np,
        instance_model_id=int(args.instance_model_id),
    )

    points_ply = out_dir / f"{prefix}_gaussian_points_local.ply"
    _save_point_cloud_ply(points_ply, means_np, colors_np)

    color_preview = out_dir / f"{prefix}_gaussian_points_multiview.png"
    _render_points_multiview(
        color_preview,
        means_np,
        colors_np,
        title=f"RigidNodes {args.instance_model_id} Gaussian Points",
    )

    solid_red = np.tile(np.array([[0.78, 0.18, 0.18]], dtype=np.float64), (len(means_np), 1))
    solid_preview = out_dir / f"{prefix}_gaussian_points_solid_red_multiview.png"
    _render_points_multiview(
        solid_preview,
        means_np,
        solid_red,
        title=f"RigidNodes {args.instance_model_id} Gaussian Points (solid red)",
    )

    high_op_mask = opacities_np[:, 0] > float(args.opacity_thresh)
    mesh_verts = None
    mesh_faces = None
    alpha_mesh_path = None
    alpha_mesh_preview = None
    alpha_mesh_solid_preview = None
    alpha_mesh_colored_ply = None
    alpha_mesh_colored_glb = None
    alpha_mesh_colored_preview = None
    alpha = None
    if int(high_op_mask.sum()) >= 200:
        filt_pts = means_np[high_op_mask]
        filt_cols = colors_np[high_op_mask]
        extents = np.ptp(filt_pts, axis=0)
        alpha = max(float(extents.max()) * float(args.alpha_shape_ratio), 0.03)
        mesh_verts, mesh_faces = _build_alpha_shape(filt_pts, filt_cols, alpha=alpha)
        alpha_mesh_path = out_dir / f"{prefix}_gaussian_alpha_mesh.ply"
        _save_mesh_ply(alpha_mesh_path, mesh_verts, mesh_faces, color_rgb=(180, 45, 45))
        alpha_mesh_preview = out_dir / f"{prefix}_gaussian_alpha_mesh_multiview.png"
        _render_mesh_multiview(
            alpha_mesh_preview,
            mesh_verts,
            mesh_faces,
            solid_color=(0.68, 0.70, 0.72),
            title=f"RigidNodes {args.instance_model_id} Alpha-shape proxy",
        )
        alpha_mesh_solid_preview = out_dir / f"{prefix}_gaussian_alpha_mesh_solid_red_multiview.png"
        _render_mesh_multiview(
            alpha_mesh_solid_preview,
            mesh_verts,
            mesh_faces,
            solid_color=(0.78, 0.18, 0.18),
            title=f"RigidNodes {args.instance_model_id} Alpha-shape proxy (solid red)",
        )
        mesh_vertex_colors = _nearest_vertex_colors(mesh_verts, filt_pts, filt_cols)
        alpha_mesh_colored_ply = out_dir / f"{prefix}_gaussian_alpha_mesh_colored.ply"
        _save_colored_mesh_ply(alpha_mesh_colored_ply, mesh_verts, mesh_faces, mesh_vertex_colors)
        alpha_mesh_colored_glb = out_dir / f"{prefix}_gaussian_alpha_mesh_colored.glb"
        _save_colored_mesh_glb(alpha_mesh_colored_glb, mesh_verts, mesh_faces, mesh_vertex_colors)
        alpha_mesh_colored_preview = out_dir / f"{prefix}_gaussian_alpha_mesh_colored_multiview.png"
        _render_colored_mesh_multiview(
            alpha_mesh_colored_preview,
            mesh_verts,
            mesh_faces,
            mesh_vertex_colors,
            title=f"RigidNodes {args.instance_model_id} Alpha-shape proxy (colored)",
        )

    summary = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "instance_model_id": int(args.instance_model_id),
        "point_count": count,
        "high_opacity_count": int(high_op_mask.sum()),
        "opacity_thresh": float(args.opacity_thresh),
        "alpha_shape_ratio": float(args.alpha_shape_ratio),
        "alpha_shape_alpha": alpha,
        "extents_xyz": np.ptp(means_np, axis=0).tolist(),
        "npz": str(npz_path),
        "points_ply": str(points_ply),
        "points_preview": str(color_preview),
        "points_solid_preview": str(solid_preview),
        "alpha_mesh_ply": str(alpha_mesh_path) if alpha_mesh_path else None,
        "alpha_mesh_preview": str(alpha_mesh_preview) if alpha_mesh_preview else None,
        "alpha_mesh_solid_preview": str(alpha_mesh_solid_preview) if alpha_mesh_solid_preview else None,
        "alpha_mesh_colored_ply": str(alpha_mesh_colored_ply) if alpha_mesh_colored_ply else None,
        "alpha_mesh_colored_glb": str(alpha_mesh_colored_glb) if alpha_mesh_colored_glb else None,
        "alpha_mesh_colored_preview": str(alpha_mesh_colored_preview) if alpha_mesh_colored_preview else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
