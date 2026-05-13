from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from horizonforge_repro.forecasting.counterphys_interactions import summarize_forecast_interactions


REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(value: str | None) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def _command_str(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_command(
    *,
    cmd: list[str],
    env: dict[str, str],
    dry_run: bool,
    step_name: str,
) -> None:
    print(f"[benchmark] {step_name}")
    print(f"[benchmark] cmd: {_command_str(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True, env=env)


def _load_protocol_anchor(protocol_json: Path) -> int:
    protocol = json.loads(protocol_json.read_text(encoding="utf-8"))
    if "anchor_instance_id" not in protocol:
        raise KeyError(f"{protocol_json} has no anchor_instance_id")
    return int(protocol["anchor_instance_id"])


def _base_env(src_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(src_dir) if not existing else f"{src_dir}:{existing}"
    return env


def _optional_arg(cmd: list[str], flag: str, value: Any) -> None:
    if value is None:
        return
    cmd.extend([flag, str(value)])


def _optional_vec_arg(cmd: list[str], flag: str, value: Any) -> None:
    if value is None:
        return
    cmd.append(flag)
    cmd.extend(str(x) for x in value)


def _forecast_command(
    *,
    python_bin: str,
    case_cfg: dict[str, Any],
    forecast_out_dir: Path,
) -> tuple[list[str], dict[str, str]]:
    drivestudio_dir = _resolve_repo_path(case_cfg["drivestudio_dir"])
    ckpt = _resolve_repo_path(case_cfg["ckpt"])
    protocol_json = _resolve_repo_path(case_cfg["protocol_json"])
    data_root = _resolve_repo_path(case_cfg["data_root"])
    if drivestudio_dir is None or ckpt is None or protocol_json is None or data_root is None:
        raise ValueError("forecast command missing required repo-relative paths")

    cmd = [
        python_bin,
        "-m",
        "horizonforge_repro.run.forecast_counterphys_sparse_control",
        "--drivestudio_dir",
        str(drivestudio_dir),
        "--ckpt",
        str(ckpt),
        "--protocol_json",
        str(protocol_json),
        "--out_dir",
        str(forecast_out_dir),
    ]
    _optional_arg(cmd, "--traj_type", case_cfg.get("traj_type"))
    _optional_arg(cmd, "--target_frames", case_cfg.get("target_frames"))
    _optional_arg(cmd, "--novel_target_frames", case_cfg.get("novel_target_frames"))
    _optional_arg(cmd, "--fps", case_cfg.get("fps"))
    _optional_arg(cmd, "--traj_slice_start", case_cfg.get("traj_slice_start"))
    _optional_arg(cmd, "--traj_slice_end", case_cfg.get("traj_slice_end"))
    _optional_arg(cmd, "--export_history_frames", case_cfg.get("export_history_frames"))
    cmd.extend(["--opts", f"data.data_root={data_root}"])

    env = _base_env(REPO_ROOT / "src")
    if str(case_cfg.get("forecast_force_cpu", 0)).lower() in {"1", "true", "yes"}:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return cmd, env


def _response_command(
    *,
    python_bin: str,
    variant_cfg: dict[str, Any],
    input_forecast_json: Path,
    response_out_json: Path,
    preview_png: Path,
) -> tuple[list[str] | None, dict[str, str]]:
    kind = str(variant_cfg["kind"])
    env = _base_env(REPO_ROOT / "src")
    if kind == "rule":
        return None, env

    if kind == "learned_mlp":
        response_ckpt = _resolve_repo_path(variant_cfg["response_ckpt"])
        cmd = [
            python_bin,
            "-m",
            "horizonforge_repro.run.apply_counterphys_response",
            "--forecast_json",
            str(input_forecast_json),
            "--response_ckpt",
            str(response_ckpt),
            "--out_json",
            str(response_out_json),
            "--device",
            str(variant_cfg.get("device", "cuda")),
            "--safe_distance_m",
            str(variant_cfg.get("safe_distance_m", 4.5)),
        ]
        return cmd, env

    if kind == "wayformer_response":
        response_ckpt = _resolve_repo_path(variant_cfg["response_ckpt"])
        cmd = [
            python_bin,
            "-m",
            "horizonforge_repro.run.apply_counterphys_wayformer_response",
            "--forecast_json",
            str(input_forecast_json),
            "--response_ckpt",
            str(response_ckpt),
            "--out_json",
            str(response_out_json),
            "--device",
            str(variant_cfg.get("device", "cuda")),
            "--safe_distance_m",
            str(variant_cfg.get("safe_distance_m", 4.5)),
        ]
        return cmd, env

    if kind == "wayformer_official":
        response_ckpt = _resolve_repo_path(variant_cfg["response_ckpt"])
        cmd = [
            python_bin,
            "-m",
            "horizonforge_repro.run.apply_counterphys_wayformer_official_response",
            "--forecast_json",
            str(input_forecast_json),
            "--response_ckpt",
            str(response_ckpt),
            "--out_json",
            str(response_out_json),
            "--device",
            str(variant_cfg.get("device", "cuda")),
            "--safe_distance_m",
            str(variant_cfg.get("safe_distance_m", 4.5)),
            "--tail_policy",
            str(variant_cfg.get("tail_policy", "original_delta")),
            "--neighbor_yaw_policy",
            str(variant_cfg.get("neighbor_yaw_policy", "keep_original")),
            "--max_step_m",
            str(variant_cfg.get("max_step_m", 5.0)),
        ]
        if variant_cfg.get("target_box_lwh") is not None:
            _optional_vec_arg(cmd, "--target_box_lwh", variant_cfg.get("target_box_lwh"))
        return cmd, env

    if kind == "joint_scene_model":
        response_ckpt = _resolve_repo_path(variant_cfg["response_ckpt"])
        cmd = [
            python_bin,
            "-m",
            "horizonforge_repro.run.apply_counterphys_joint_scene_model",
            "--forecast_json",
            str(input_forecast_json),
            "--response_ckpt",
            str(response_ckpt),
            "--out_json",
            str(response_out_json),
            "--device",
            str(variant_cfg.get("device", "cuda")),
            "--safe_distance_m",
            str(variant_cfg.get("safe_distance_m", 4.5)),
        ]
        _optional_arg(cmd, "--selector_ckpt", _resolve_repo_path(variant_cfg.get("selector_ckpt")))
        _optional_arg(cmd, "--selector_threshold", variant_cfg.get("selector_threshold"))
        _optional_arg(cmd, "--selector_topk", variant_cfg.get("selector_topk"))
        if bool(variant_cfg.get("selector_force_at_least_one", False)):
            cmd.append("--selector_force_at_least_one")
        return cmd, env

    if kind == "intersim_lite":
        cmd = [
            python_bin,
            "-m",
            "horizonforge_repro.run.apply_counterphys_intersim_lite_response",
            "--forecast-json",
            str(input_forecast_json),
            "--output-json",
            str(response_out_json),
            "--preview-png",
            str(preview_png),
            "--influence-distance-m",
            str(variant_cfg.get("influence_distance_m", 8.0)),
            "--brake-frames",
            str(variant_cfg.get("brake_frames", 8)),
            "--stop-margin-frames",
            str(variant_cfg.get("stop_margin_frames", 4)),
            "--hold-frames",
            str(variant_cfg.get("hold_frames", 12)),
            "--resume-speedup",
            str(variant_cfg.get("resume_speedup", 1.35)),
        ]
        return cmd, env

    raise ValueError(f"unsupported variant kind: {kind}")


def _render_command(
    *,
    python_bin: str,
    case_cfg: dict[str, Any],
    anchor_instance_id: int,
    forecast_json: Path,
    render_out_dir: Path,
    disable_forecast_neighbors: bool,
) -> tuple[list[str], dict[str, str]]:
    drivestudio_dir = _resolve_repo_path(case_cfg["drivestudio_dir"])
    ckpt = _resolve_repo_path(case_cfg["ckpt"])
    mesh_path = _resolve_repo_path(case_cfg["mesh_path"])
    data_root = _resolve_repo_path(case_cfg["data_root"])
    if drivestudio_dir is None or ckpt is None or mesh_path is None or data_root is None:
        raise ValueError("render command missing required repo-relative paths")

    cmd = [
        python_bin,
        "-m",
        "horizonforge_repro.run.render_omnire_mesh_replacement",
        "--drivestudio_dir",
        str(drivestudio_dir),
        "--ckpt",
        str(ckpt),
        "--mesh_path",
        str(mesh_path),
        "--mode",
        "insert",
        "--anchor_instance_id",
        str(anchor_instance_id),
        "--forecast_json",
        str(forecast_json),
        "--out_dir",
        str(render_out_dir),
        "--original_mp4",
        "original.mp4",
        "--replaced_mp4",
        "inserted.mp4",
        "--compare_mp4",
        "compare.mp4",
        "--mesh_only_mp4",
        "mesh_only.mp4",
        "--background_mp4",
        "edited_background.mp4",
    ]
    _optional_arg(cmd, "--traj_type", case_cfg.get("traj_type"))
    _optional_arg(cmd, "--target_frames", case_cfg.get("target_frames"))
    _optional_arg(cmd, "--novel_target_frames", case_cfg.get("novel_target_frames"))
    _optional_arg(cmd, "--traj_slice_start", case_cfg.get("traj_slice_start"))
    _optional_arg(cmd, "--traj_slice_end", case_cfg.get("traj_slice_end"))
    _optional_arg(cmd, "--fps", case_cfg.get("fps"))
    _optional_arg(cmd, "--target_triangles", case_cfg.get("target_triangles"))
    _optional_vec_arg(cmd, "--mesh_pre_rotate_xyz_deg", case_cfg.get("mesh_pre_rotate_xyz_deg"))
    _optional_arg(cmd, "--mesh_yaw_offset_deg", case_cfg.get("mesh_yaw_offset_deg"))
    _optional_arg(cmd, "--mesh_scale_mult", case_cfg.get("mesh_scale_mult"))
    _optional_arg(cmd, "--mesh_scale_mode", case_cfg.get("mesh_scale_mode"))
    _optional_arg(cmd, "--depth_epsilon", case_cfg.get("depth_epsilon"))
    _optional_arg(cmd, "--contact_band_height", case_cfg.get("contact_band_height"))
    _optional_arg(cmd, "--shadow_dx", case_cfg.get("shadow_dx"))
    _optional_arg(cmd, "--shadow_dy", case_cfg.get("shadow_dy"))
    _optional_arg(cmd, "--shadow_dilate", case_cfg.get("shadow_dilate"))
    _optional_arg(cmd, "--shadow_blur", case_cfg.get("shadow_blur"))
    _optional_arg(cmd, "--shadow_strength", case_cfg.get("shadow_strength"))
    _optional_arg(cmd, "--edge_feather_radius", case_cfg.get("edge_feather_radius"))
    _optional_arg(cmd, "--harmonize_ring_inner", case_cfg.get("harmonize_ring_inner"))
    _optional_arg(cmd, "--harmonize_ring_outer", case_cfg.get("harmonize_ring_outer"))
    _optional_arg(cmd, "--harmonize_strength", case_cfg.get("harmonize_strength"))
    _optional_arg(cmd, "--material_shader", case_cfg.get("material_shader"))
    texture_image_path = _resolve_repo_path(case_cfg.get("texture_image_path"))
    if texture_image_path is not None:
        cmd.extend(["--texture_image_path", str(texture_image_path)])
    if disable_forecast_neighbors:
        cmd.append("--disable_forecast_neighbors")
    cmd.extend(["--opts", f"data.data_root={data_root}"])
    return cmd, _base_env(REPO_ROOT / "src")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the scene23 CounterPhys benchmark cases and response variants.")
    parser.add_argument(
        "--manifest_json",
        default=str(REPO_ROOT / "examples" / "counterphys_scene23_benchmark_v1.json"),
    )
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--case_ids", nargs="*", default=None)
    parser.add_argument("--variant_ids", nargs="*", default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--continue_on_error", action="store_true")
    args = parser.parse_args()

    manifest_path = _resolve_repo_path(args.manifest_json)
    if manifest_path is None or not manifest_path.exists():
        raise FileNotFoundError(args.manifest_json)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    defaults = manifest.get("defaults", {})
    cases = manifest.get("cases", [])
    variants = manifest.get("variants", [])
    selected_case_ids = set(args.case_ids or [])
    selected_variant_ids = set(args.variant_ids or [])

    out_dir_cfg = args.out_dir or manifest.get("out_dir") or "work_dirs/counterphys_benchmark_scene23_v1"
    out_root = _resolve_repo_path(out_dir_cfg)
    if out_root is None:
        raise ValueError("out_dir resolved to None")
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "manifest_json": str(manifest_path),
        "out_dir": str(out_root),
        "python_bin": args.python_bin,
        "dry_run": bool(args.dry_run),
        "skip_existing": bool(args.skip_existing),
        "results": [],
    }
    summary_path = out_root / "benchmark_run_summary.json"

    for case in cases:
        if not case.get("enabled", True):
            continue
        case_id = str(case["case_id"])
        if selected_case_ids and case_id not in selected_case_ids:
            continue
        case_cfg = _merge_dict(defaults, case)
        case_dir = out_root / case_id
        forecast_out_dir = case_dir / "forecast_base"
        forecast_json = forecast_out_dir / "forecast.json"
        protocol_json = _resolve_repo_path(case_cfg["protocol_json"])
        if protocol_json is None or not protocol_json.exists():
            raise FileNotFoundError(f"missing protocol_json for case {case_id}: {case_cfg['protocol_json']}")
        anchor_instance_id = int(case_cfg.get("anchor_instance_id", _load_protocol_anchor(protocol_json)))

        try:
            if not (args.skip_existing and forecast_json.exists()):
                forecast_cmd, forecast_env = _forecast_command(
                    python_bin=args.python_bin,
                    case_cfg=case_cfg,
                    forecast_out_dir=forecast_out_dir,
                )
                _run_command(
                    cmd=forecast_cmd,
                    env=forecast_env,
                    dry_run=args.dry_run,
                    step_name=f"{case_id}: forecast_base",
                )
        except Exception as exc:  # noqa: BLE001
            record = {
                "case_id": case_id,
                "variant_id": None,
                "status": "forecast_error",
                "error": str(exc),
            }
            summary["results"].append(record)
            _write_json(summary_path, summary)
            if not args.continue_on_error:
                raise
            continue

        for variant in variants:
            if not variant.get("enabled", True):
                continue
            variant_id = str(variant["variant_id"])
            if selected_variant_ids and variant_id not in selected_variant_ids:
                continue
            variant_cfg = dict(variant)
            kind = str(variant_cfg["kind"])
            variant_dir = case_dir / "variants" / variant_id
            response_json = variant_dir / "forecast_response.json"
            response_preview_png = variant_dir / "trajectory_preview_response.png"
            render_out_dir = variant_dir / "render"
            render_manifest = render_out_dir / "manifest.json"

            try:
                forecast_for_render = forecast_json
                if kind != "rule":
                    forecast_for_render = response_json
                    if not (args.skip_existing and response_json.exists()):
                        response_cmd, response_env = _response_command(
                            python_bin=args.python_bin,
                            variant_cfg=variant_cfg,
                            input_forecast_json=forecast_json,
                            response_out_json=response_json,
                            preview_png=response_preview_png,
                        )
                        if response_cmd is not None:
                            _run_command(
                                cmd=response_cmd,
                                env=response_env,
                                dry_run=args.dry_run,
                                step_name=f"{case_id}: {variant_id} response",
                            )

                if not (args.skip_existing and render_manifest.exists()):
                    render_cmd, render_env = _render_command(
                        python_bin=args.python_bin,
                        case_cfg=case_cfg,
                        anchor_instance_id=anchor_instance_id,
                        forecast_json=forecast_for_render,
                        render_out_dir=render_out_dir,
                        disable_forecast_neighbors=bool(variant_cfg.get("render_disable_forecast_neighbors", False)),
                    )
                    _run_command(
                        cmd=render_cmd,
                        env=render_env,
                        dry_run=args.dry_run,
                        step_name=f"{case_id}: {variant_id} render",
                    )

                interaction_summary_json = variant_dir / "interaction_summary.json"
                interaction_summary = None
                if not args.dry_run and forecast_for_render.exists():
                    forecast_payload = _read_json(forecast_for_render)
                    interaction_summary = forecast_payload.get("interaction_summary")
                    if not interaction_summary:
                        interaction_summary = summarize_forecast_interactions(forecast_payload)
                    _write_json(
                        interaction_summary_json,
                        {
                            "case_id": case_id,
                            "variant_id": variant_id,
                            "kind": kind,
                            "forecast_json": str(forecast_for_render),
                            "interaction_summary": interaction_summary,
                        },
                    )

                summary["results"].append(
                    {
                        "case_id": case_id,
                        "variant_id": variant_id,
                        "kind": kind,
                        "protocol_json": str(protocol_json),
                        "forecast_json": str(forecast_json),
                        "response_json": str(response_json) if kind != "rule" else None,
                        "render_dir": str(render_out_dir),
                        "render_manifest": str(render_manifest),
                        "interaction_summary_json": str(interaction_summary_json) if not args.dry_run else None,
                        "interaction_summary": interaction_summary,
                        "disable_forecast_neighbors": bool(variant_cfg.get("render_disable_forecast_neighbors", False)),
                        "status": "ok",
                    }
                )
                _write_json(summary_path, summary)
            except Exception as exc:  # noqa: BLE001
                summary["results"].append(
                    {
                        "case_id": case_id,
                        "variant_id": variant_id,
                        "kind": kind,
                        "status": "variant_error",
                        "error": str(exc),
                    }
                )
                _write_json(summary_path, summary)
                if not args.continue_on_error:
                    raise

    _write_json(summary_path, summary)
    print(f"[benchmark] wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
