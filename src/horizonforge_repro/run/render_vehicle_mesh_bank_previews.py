import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_mesh_for_open3d(mesh_path: Path, target_faces: int):
    import open3d as o3d
    import trimesh

    mesh = trimesh.load(mesh_path, force="mesh")
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    o3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))

    colors = np.full((len(mesh.vertices), 3), 0.66, dtype=np.float64)
    visual = getattr(mesh, "visual", None)
    vertex_colors = getattr(visual, "vertex_colors", None) if visual is not None else None
    if vertex_colors is not None and len(vertex_colors) == len(mesh.vertices):
        colors = np.asarray(vertex_colors[:, :3], dtype=np.float64) / 255.0
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    o3d_mesh.compute_vertex_normals()
    if target_faces > 0 and len(o3d_mesh.triangles) > target_faces:
        o3d_mesh = o3d_mesh.simplify_quadric_decimation(target_faces)
        o3d_mesh.compute_vertex_normals()

    bbox = o3d_mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    o3d_mesh.translate(-center)
    return o3d_mesh


def _render_mesh_open3d(mesh_path: Path, out_path: Path, width: int, height: int, target_faces: int) -> None:
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    import open3d as o3d

    mesh = _load_mesh_for_open3d(mesh_path, target_faces=target_faces)
    bbox = mesh.get_axis_aligned_bounding_box()
    extent = np.asarray(bbox.get_extent(), dtype=np.float64)
    radius = float(max(np.linalg.norm(extent), 1.0))
    center = np.zeros(3, dtype=np.float64)

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLit"
    material.base_color = [0.72, 0.72, 0.72, 1.0]
    renderer.scene.add_geometry("mesh", mesh, material)
    renderer.scene.scene.set_sun_light([0.35, -0.55, -0.75], [1.0, 1.0, 1.0], 75000)
    renderer.scene.scene.enable_sun_light(True)

    eye = center + np.array([0.85 * radius, -1.65 * radius, 0.72 * radius], dtype=np.float64)
    renderer.setup_camera(38.0, center, eye, [0.0, 0.0, 1.0])
    image = np.asarray(renderer.render_to_image())
    Image.fromarray(image).save(out_path)


def _render_mesh_matplotlib(mesh_path: Path, out_path: Path, width: int, height: int, target_faces: int) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import trimesh
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    mesh = trimesh.load(mesh_path, force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"Empty mesh: {mesh_path}")

    if target_faces > 0 and len(faces) > target_faces:
        rng = np.random.default_rng(12345)
        face_idx = rng.choice(len(faces), size=target_faces, replace=False)
        faces = faces[face_idx]

    vertices = vertices - ((vertices.min(axis=0) + vertices.max(axis=0)) / 2.0)
    extents = np.maximum(vertices.max(axis=0) - vertices.min(axis=0), 1e-6)
    max_extent = float(extents.max())
    vertices = vertices / max_extent

    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([0.35, -0.55, 0.76], dtype=np.float64)
    light /= np.linalg.norm(light)
    shade = np.clip((normals @ light) * 0.55 + 0.45, 0.22, 0.95)
    base = np.array([0.68, 0.70, 0.72], dtype=np.float64)
    face_colors = np.clip(shade[:, None] * base[None, :], 0.0, 1.0)

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    poly = Poly3DCollection(tri, facecolors=face_colors, linewidths=0.0, antialiased=False)
    ax.add_collection3d(poly)
    lim = 0.62
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=24, azim=-58)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white", transparent=False)
    plt.close(fig)


def _render_mesh(mesh_path: Path, out_path: Path, width: int, height: int, target_faces: int, backend: str) -> None:
    if backend == "open3d":
        _render_mesh_open3d(mesh_path, out_path, width=width, height=height, target_faces=target_faces)
    elif backend == "matplotlib":
        _render_mesh_matplotlib(mesh_path, out_path, width=width, height=height, target_faces=target_faces)
    else:
        raise ValueError(f"Unsupported backend: {backend}")


def _make_contact_sheet(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    max_items: int,
    cell_w: int = 240,
    cell_h: int = 190,
    label_h: int = 52,
) -> None:
    font = ImageFont.load_default()
    rows = rows[:max_items]
    cols = 4
    sheet_rows = int(np.ceil(len(rows) / cols))
    sheet = Image.new("RGB", (cols * cell_w, sheet_rows * (cell_h + label_h)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for idx, row in enumerate(rows):
        x = (idx % cols) * cell_w
        y = (idx // cols) * (cell_h + label_h)
        label = (
            f"id={row['instance_id']} area={int(row.get('area', 0))} sam={row.get('sam_score', -1):.2f}\n"
            f"v={row.get('vertices')} f={row.get('faces')}"
        )
        draw.text((x + 6, y + 4), label, fill=(0, 0, 0), font=font)
        image = Image.open(row["render_path"]).convert("RGB")
        image.thumbnail((cell_w - 10, cell_h - 10), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (cell_w, cell_h), (245, 245, 245))
        tile.paste(image, ((cell_w - image.width) // 2, (cell_h - image.height) // 2))
        sheet.paste(tile, (x, y + label_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render canonical previews for a vehicle mesh asset bank.")
    parser.add_argument("--asset_bank_dir", required=True)
    parser.add_argument("--manifest_json", default="")
    parser.add_argument("--instance_ids", default="", help="Optional comma-separated instance ids to render.")
    parser.add_argument("--max_items", type=int, default=0, help="0 renders all assets in the manifest.")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--target_faces", type=int, default=60000)
    parser.add_argument("--backend", default="matplotlib", choices=["matplotlib", "open3d"])
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    asset_bank_dir = Path(args.asset_bank_dir).resolve()
    manifest_path = Path(args.manifest_json) if args.manifest_json else asset_bank_dir / "vehicle_mesh_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = sorted(manifest["items"], key=lambda row: row.get("area", 0.0), reverse=True)
    if args.instance_ids.strip():
        wanted = {int(item.strip()) for item in args.instance_ids.split(",") if item.strip()}
        rows = [row for row in rows if int(row["instance_id"]) in wanted]
    if args.max_items and args.max_items > 0:
        rows = rows[: args.max_items]

    rendered_rows = []
    for idx, row in enumerate(rows, start=1):
        mesh_path = Path(row["mesh_path"]) if row.get("mesh_path") else None
        if mesh_path is None or not mesh_path.exists():
            continue
        out_dir = mesh_path.parent
        render_path = out_dir / "mesh_render_iso.png"
        print(f"[{idx}/{len(rows)}] render instance {row['instance_id']} -> {render_path}", flush=True)
        if not (args.skip_existing and render_path.exists()):
            _render_mesh(
                mesh_path=mesh_path,
                out_path=render_path,
                width=args.width,
                height=args.height,
                target_faces=args.target_faces,
                backend=args.backend,
            )
        row = dict(row)
        row["render_path"] = str(render_path)
        rendered_rows.append(row)

    preview_manifest = {
        "asset_bank_dir": str(asset_bank_dir),
        "count": len(rendered_rows),
        "items": rendered_rows,
    }
    (asset_bank_dir / "vehicle_mesh_render_manifest.json").write_text(
        json.dumps(preview_manifest, indent=2),
        encoding="utf-8",
    )
    _make_contact_sheet(
        rendered_rows,
        asset_bank_dir / "mesh_render_all_preview.jpg",
        max_items=len(rendered_rows),
    )
    print(f"[ok] wrote {asset_bank_dir / 'mesh_render_all_preview.jpg'}", flush=True)


if __name__ == "__main__":
    main()
