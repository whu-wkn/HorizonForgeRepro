#!/usr/bin/env python3
"""Inspect how a CounterPhys forecast can be mapped to InterSim.

This is a diagnostic bridge, not a full InterSim runner.  It makes the
interface explicit before we wire InterSim into the rendering loop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _xy(points: list[list[float]]) -> np.ndarray:
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected Nx>=2 points, got shape {arr.shape}")
    return arr[:, :2]


def _mean_shift(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return float(np.linalg.norm(a[:n] - b[:n], axis=1).mean())


def _max_step(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).max())


def _min_distance(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    return float(np.linalg.norm(a[:n] - b[:n], axis=1).min())


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _inspect_repo(repo: Path) -> dict[str, Any]:
    model_path_candidates = {
        "relation_pred_config_path": repo
        / "simulator/prediction/M2I/relation_predictor/pretrained/infPred.NoTail.timeOffset.loopx2.IA.v2x.NonStop20.noIntention.0424.model.60.bin",
        "marginal_pred_config_path": repo
        / "simulator/prediction/M2I/marginal_prediction/pretrained/8S.raster.maskNonInfFilterSteadyP5.Loopx10.0410.model.9.bin",
        "guided_pred_config_path": repo
        / "simulator/prediction/M2I/guilded_m_pred/pretrained/LowSpeedGoalDn.model.30.bin",
        "bundled_relation_file": repo
        / "simulator/pred_relations.dict.eval.model.14.bin.2021-07-15-04-15-32",
    }
    return {
        "repo": str(repo),
        "exists": repo.exists(),
        "sim_py_exists": (repo / "simulator/sim.py").exists(),
        "config_py_exists": (repo / "simulator/config.py").exists(),
        "model_files": {
            name: {"path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0}
            for name, path in model_path_candidates.items()
        },
    }


def _summarize_forecast(forecast: dict[str, Any]) -> dict[str, Any]:
    target = forecast["target_agent"]
    target_xy = _xy(target["world_positions_xyz"])
    neighbors = []
    for n in forecast.get("neighbors", []):
        original = _xy(n["original_positions_xyz"])
        predicted = _xy(n["predicted_positions_xyz"])
        neighbors.append(
            {
                "instance_id": str(n["instance_id"]),
                "response_mode": n.get("response_mode", ""),
                "history_frames": len(n.get("history_positions_xyz", [])),
                "future_frames": len(n.get("predicted_positions_xyz", [])),
                "mean_shift_m": _mean_shift(original, predicted),
                "max_pred_step_m": _max_step(predicted),
                "min_dist_to_target_original_m": _min_distance(original, target_xy),
                "min_dist_to_target_predicted_m": _min_distance(predicted, target_xy),
            }
        )
    return {
        "task_type": forecast.get("task_type"),
        "frame_indices": forecast.get("frame_indices", []),
        "history_frame_indices": forecast.get("history_frame_indices", []),
        "target_future_frames": len(target_xy),
        "neighbor_count": len(neighbors),
        "target_start_xy": target_xy[0].round(3).tolist(),
        "target_end_xy": target_xy[-1].round(3).tolist(),
        "target_max_step_m": _max_step(target_xy),
        "neighbors": neighbors,
    }


def _write_summary_text(path: Path, forecast_summary: dict[str, Any], repo_summary: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("CounterPhys -> InterSim 接入检查")
    lines.append("")
    lines.append("1. 当前 CounterPhys forecast 的输入输出")
    lines.append(f"- 任务类型: {forecast_summary['task_type']}")
    lines.append(f"- 历史帧: {forecast_summary['history_frame_indices'][:3]} ... {forecast_summary['history_frame_indices'][-3:]}")
    lines.append(f"- 未来帧: {forecast_summary['frame_indices'][:3]} ... {forecast_summary['frame_indices'][-3:]}")
    lines.append(f"- 插入车 future 帧数: {forecast_summary['target_future_frames']}")
    lines.append(f"- 邻车数量: {forecast_summary['neighbor_count']}")
    lines.append(f"- 插入车 start/end xy: {forecast_summary['target_start_xy']} -> {forecast_summary['target_end_xy']}")
    lines.append(f"- 插入车最大单帧位移: {forecast_summary['target_max_step_m']:.3f} m")
    lines.append("")
    lines.append("2. 邻车响应摘要")
    for n in forecast_summary["neighbors"]:
        lines.append(
            "- id={instance_id} mode={response_mode} mean_shift={mean_shift_m:.3f}m "
            "min_dist(orig->{min_dist_to_target_original_m:.3f}m, pred->{min_dist_to_target_predicted_m:.3f}m) "
            "max_step={max_pred_step_m:.3f}m".format(**n)
        )
    lines.append("")
    lines.append("3. InterSim 任务接口")
    lines.append("- 输入: Waymo/NuPlan 场景字典、controlled/ego agent 当前状态和计划轨迹、环境车状态、地图路网、关系/轨迹预测器。")
    lines.append("- 输出: 闭环 rollout 后的所有 agent 轨迹、冲突关系、动作标签(stop/yield/controlled)、碰撞/进度等指标。")
    lines.append("- 和我们最关键的对应: 插入车轨迹应该作为 controlled/ego plan；原场景车辆作为 env agents 由 InterSim env planner 更新。")
    lines.append("")
    lines.append("4. 当前缺口")
    lines.append("- 本地没有 WOMD tfexample 文件，不能直接跑官方 sim.py 的 Waymo loader。")
    lines.append("- InterSim 默认配置引用的 M2I marginal/relation/guided predictor 权重缺失。")
    lines.append("- 我们已有 DriveStudio/OmniRe 处理后轨迹，但它不是 InterSim 官方 Waymo tfexample 格式；需要适配 state dict 或补下载 tfexample。")
    lines.append("- 当前 CounterPhys forecast 只有 agent 轨迹，缺完整 InterSim road graph / traffic light / route / goal_pts 字段。")
    lines.append("")
    lines.append("5. 本地 InterSim 依赖状态")
    lines.append(f"- InterSim repo: {repo_summary['repo']}")
    for name, info in repo_summary["model_files"].items():
        lines.append(f"- {name}: exists={info['exists']} size={info['size_bytes']} path={info['path']}")
    lines.append("")
    lines.append("6. 建议接入路线")
    lines.append("- 短期: 用 InterSim 的 collision/relation/yield 逻辑重写一个 CounterPhys adapter，直接吃我们现有 forecast JSON。")
    lines.append("- 中期: 下载 WOMD tfexample + M2I 权重，跑通官方 InterSim demo，再把插入车轨迹接成 ego planner。")
    lines.append("- 长期: 将 InterSim/ProSim 作为主交互响应 baseline；我们的方法在其上做 partial-control + physics-aware rendering。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mapping_json(path: Path, forecast_summary: dict[str, Any], repo_summary: dict[str, Any]) -> None:
    mapping = {
        "counterphys_to_intersim_mapping": {
            "target_agent.world_positions_xyz": "InterSim controlled/ego agent pose future plan",
            "target_agent.yaw_deg": "InterSim controlled/ego pose yaw, after convention conversion",
            "neighbors[*].history_positions_xyz": "InterSim env agent past/current pose history",
            "neighbors[*].original_positions_xyz": "InterSim env agent default future / playback prior",
            "neighbors[*].predicted_positions_xyz": "InterSim env agent response trajectory output candidate",
            "missing_road_graph": "InterSim current_state['road']",
            "missing_relation_predictor_weights": "M2I relation/marginal/guided predictors",
        },
        "forecast_summary": forecast_summary,
        "repo_summary": repo_summary,
    }
    path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _plot_overview(path: Path, forecast: dict[str, Any], forecast_summary: dict[str, Any]) -> None:
    target_xy = _xy(forecast["target_agent"]["world_positions_xyz"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    ax.plot(target_xy[:, 0], target_xy[:, 1], color="tab:red", linewidth=3, label="inserted target future")
    ax.scatter(target_xy[0, 0], target_xy[0, 1], color="tab:red", marker="o", s=80, label="target start")
    ax.scatter(target_xy[-1, 0], target_xy[-1, 1], color="tab:red", marker="x", s=100, label="target end")
    for n in forecast.get("neighbors", []):
        original = _xy(n["original_positions_xyz"])
        predicted = _xy(n["predicted_positions_xyz"])
        label = f"id {n['instance_id']}"
        ax.plot(original[:, 0], original[:, 1], color="0.65", linestyle="--", linewidth=1.5)
        ax.plot(predicted[:, 0], predicted[:, 1], linewidth=2, label=label)
    ax.set_title("CounterPhys forecast: target + neighbor responses")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.axis("off")
    lines = [
        "InterSim integration status",
        "",
        "Best-matching task:",
        "  controlled/ego plan -> env response",
        "",
        "Directly mappable fields:",
        "  target future -> controlled plan",
        "  neighbor histories -> env agents",
        "  neighbor predicted -> response output",
        "",
        "Missing for official InterSim:",
        "  WOMD tfexample",
        "  M2I marginal/relation/guided weights",
        "  full road graph / traffic light / route",
        "",
        "Next:",
        "  build CounterPhys adapter first;",
        "  then run full InterSim with data/weights.",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=12, family="monospace")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast-json", type=Path, required=True)
    parser.add_argument("--intersim-root", type=Path, default=Path("third_party/InterSim"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    forecast = _load_json(args.forecast_json)
    forecast_summary = _summarize_forecast(forecast)
    repo_summary = _inspect_repo(args.intersim_root)

    _write_summary_text(args.output_dir / "intersim_candidate_summary.txt", forecast_summary, repo_summary)
    _write_mapping_json(args.output_dir / "intersim_candidate_mapping.json", forecast_summary, repo_summary)
    _plot_overview(args.output_dir / "intersim_candidate_overview.png", forecast, forecast_summary)

    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
