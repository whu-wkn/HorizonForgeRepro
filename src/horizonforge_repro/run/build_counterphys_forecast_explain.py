from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _arr(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _xy(points: Any) -> np.ndarray:
    pts = _arr(points)
    if pts.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return pts[:, :2]


def _path_stats(target_xy: np.ndarray, original_xy: np.ndarray, predicted_xy: np.ndarray) -> dict[str, float]:
    n = min(len(target_xy), len(original_xy), len(predicted_xy))
    if n == 0:
        return {}
    target_xy = target_xy[:n]
    original_xy = original_xy[:n]
    predicted_xy = predicted_xy[:n]
    original_dist = np.linalg.norm(original_xy - target_xy, axis=1)
    predicted_dist = np.linalg.norm(predicted_xy - target_xy, axis=1)
    shift = np.linalg.norm(predicted_xy - original_xy, axis=1)
    pred_step = np.linalg.norm(np.diff(predicted_xy, axis=0), axis=1) if n > 1 else np.zeros(0)
    return {
        "min_dist_original_m": float(original_dist.min()),
        "min_dist_predicted_m": float(predicted_dist.min()),
        "mean_response_shift_m": float(shift.mean()),
        "max_response_shift_m": float(shift.max()),
        "final_response_shift_m": float(shift[-1]),
        "max_predicted_step_m": float(pred_step.max()) if len(pred_step) else 0.0,
    }


def _load_train_summary(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    return json.loads(path.read_text())


def _write_text_reports(
    out_dir: Path,
    forecast_path: Path,
    train_summary_path: Path | None,
    forecast: dict[str, Any],
    train_summary: dict[str, Any],
    agent_rows: list[dict[str, Any]],
) -> None:
    frame_indices = forecast.get("frame_indices", [])
    history_frame_indices = forecast.get("history_frame_indices", [])
    target = forecast["target_agent"]
    target_positions = target["world_positions_xyz"]
    target_yaw = target.get("yaw_deg", [])
    target_speed = target.get("speed_mps", [])

    lines = [
        "CounterPhys 轨迹生成与交互预测梳理",
        "=" * 40,
        "",
        "1. 当前任务输入",
        "- 用户/协议给定：插入一辆新车，并给一条高层 turn-left / sparse-control 意图。",
        "- 场景底座：OmniRe scene23 的 3D Gaussian + 动态 RigidNodes。",
        "- 目标车输入：插入车 mesh + 稀疏控制轨迹 / 可见 turn-left 目标轨迹。",
        "- 邻车输入：每辆邻车 20 帧历史轨迹 history_positions_xyz，当前使用 frame 30..49。",
        "- 预测时间窗：60 帧未来，当前使用 frame 50..109。",
        "",
        "2. 当前任务输出",
        "- 插入车未来轨迹：target_agent.world_positions_xyz / yaw_deg / speed_mps。",
        "- 邻车响应未来：每个 neighbor 的 predicted_positions_xyz。",
        "- 对照轨迹：每个 neighbor 的 original_positions_xyz，用来比较模型是否改变了原车未来。",
        "- 后续渲染：把 target_agent + neighbor predicted_positions 接回 OmniRe 渲染器。",
        "",
        "3. 这版 forecast 文件",
        f"- forecast_json: {forecast_path}",
        f"- frame_indices: {frame_indices[:3]} ... {frame_indices[-3:]}，共 {len(frame_indices)} 帧",
        f"- history_frame_indices: {history_frame_indices[:3]} ... {history_frame_indices[-3:]}，共 {len(history_frame_indices)} 帧",
        f"- anchor_instance_id: {forecast.get('anchor_instance_id')}",
        f"- debug_note: {forecast.get('debug_note', '')}",
        "",
        "4. 插入车 target_agent 摘要",
        f"- 起点 xyz: {np.round(target_positions[0], 3).tolist()}",
        f"- 中点 xyz: {np.round(target_positions[len(target_positions)//2], 3).tolist()}",
        f"- 终点 xyz: {np.round(target_positions[-1], 3).tolist()}",
        f"- 起点 yaw: {target_yaw[0]:.2f} deg" if target_yaw else "- 起点 yaw: N/A",
        f"- 中点 yaw: {target_yaw[len(target_yaw)//2]:.2f} deg" if target_yaw else "- 中点 yaw: N/A",
        f"- 终点 yaw: {target_yaw[-1]:.2f} deg" if target_yaw else "- 终点 yaw: N/A",
        f"- 平均速度: {float(np.mean(target_speed)):.3f} m/s" if target_speed else "- 平均速度: N/A",
        "",
        "5. 开源模型与训练状态",
        "- 当前接入的是 UniTraj 体系里的 official Wayformer 风格模型，作为邻车 response predictor。",
        "- 它不是直接下载到的公开 Waymo checkpoint；我们用 scene23 interaction samples 自训了一个 CounterPhys 版本。",
        "- 模型输入：目标车未来轨迹 + 邻车历史轨迹 + 局部多车上下文。",
        "- 模型输出：每辆邻车的未来响应轨迹候选；当前选择概率最高/指标最优模式写入 predicted_positions_xyz。",
        f"- train_summary: {train_summary_path if train_summary_path else 'N/A'}",
    ]

    if train_summary:
        history = train_summary.get("history", [])
        best = train_summary.get("best", {})
        if not best and history:
            best = min(history, key=lambda row: float(row.get("minFDE", math.inf)))
        if best:
            lines.extend(
                [
                    f"- best epoch: {best.get('epoch')}",
                    f"- best minADE: {best.get('minADE')}",
                    f"- best minFDE: {best.get('minFDE')}",
                ]
            )
        if history:
            last = history[-1]
            lines.extend(
                [
                    f"- latest epoch: {last.get('epoch')}",
                    f"- latest minADE: {last.get('minADE')}",
                    f"- latest minFDE: {last.get('minFDE')}",
                ]
            )

    lines.extend(
        [
            "",
            "6. 邻车响应摘要",
            "instance_id | mode | min_dist(original->target) | min_dist(predicted->target) | mean_shift | max_shift | max_step",
        ]
    )
    for row in agent_rows:
        lines.append(
            f"{row['instance_id']} | {row['response_mode']} | "
            f"{row['min_dist_original_m']:.3f} | {row['min_dist_predicted_m']:.3f} | "
            f"{row['mean_response_shift_m']:.3f} | {row['max_response_shift_m']:.3f} | {row['max_predicted_step_m']:.3f}"
        )

    lines.extend(
        [
            "",
            "7. 现在的风险点",
            "- 这版已经修掉了邻车 yaw 覆盖，所以不会再因为预测 yaw 造成原地乱转。",
            "- 这版 forecast 是 CPU 侧已生成结果；GPU 恢复后才能接 OmniRe/gsplat 渲染。",
            "- 当前模型还只在少量 scene23 数据上训练，不能当最终论文模型，只能作为可跑通的 learned-response 原型。",
        ]
    )

    (out_dir / "counterphys_forecasting_workflow.txt").write_text("\n".join(lines) + "\n")

    md = ["# CounterPhys 轨迹生成与交互预测梳理", ""]
    md.extend(lines[2:])
    (out_dir / "counterphys_forecasting_workflow.md").write_text("\n".join(md) + "\n")

    table_lines = [
        "instance_id\tmode\tframe\thist_x\thist_y\torig_x\torig_y\tpred_x\tpred_y",
    ]
    neighbors = forecast.get("neighbors", [])
    for n in neighbors:
        iid = n["instance_id"]
        mode = n.get("response_mode", "")
        hist = _xy(n.get("history_positions_xyz", []))
        orig = _xy(n.get("original_positions_xyz", []))
        pred = _xy(n.get("predicted_positions_xyz", []))
        max_len = max(len(hist), len(orig), len(pred))
        for i in range(max_len):
            vals: list[str] = [str(iid), mode, str(i)]
            for arr in (hist, orig, pred):
                if i < len(arr):
                    vals.extend([f"{arr[i,0]:.3f}", f"{arr[i,1]:.3f}"])
                else:
                    vals.extend(["", ""])
            table_lines.append("\t".join(vals))
    (out_dir / "neighbor_trajectory_full_table.tsv").write_text("\n".join(table_lines) + "\n")


def _plot_pipeline(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axis("off")
    boxes = [
        ("Language / Sparse Control", "turn-left intent\\nvisible target path"),
        ("Target Trajectory", "60-frame future\\nposition + yaw + speed"),
        ("Neighbor History", "5 neighbors\\n20-frame history"),
        ("Wayformer Response", "target future as condition\\npredict neighbor futures"),
        ("OmniRe Rendering", "Gaussian scene + mesh\\nrender edited video"),
    ]
    xs = np.linspace(0.08, 0.92, len(boxes))
    y = 0.56
    for i, (title, body) in enumerate(boxes):
        ax.text(
            xs[i],
            y,
            f"{title}\n{body}",
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f3f7ff", ec="#315f9b", lw=1.5),
        )
        if i < len(boxes) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.08, y),
                xytext=(xs[i] + 0.08, y),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"),
            )
    ax.text(
        0.5,
        0.12,
        "Key distinction: target car trajectory is the edit condition; neighbor trajectories are predicted responses.",
        ha="center",
        va="center",
        fontsize=11,
        color="#333333",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "pipeline_overview.png", dpi=180)
    plt.close(fig)


def _plot_trajectory_io(out_dir: Path, forecast: dict[str, Any], agent_rows: list[dict[str, Any]]) -> None:
    target_xy = _xy(forecast["target_agent"]["world_positions_xyz"])
    neighbors = forecast.get("neighbors", [])

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.set_title("CounterPhys trajectory I/O (top-down XY)")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="box")

    ax.plot(target_xy[:, 0], target_xy[:, 1], color="#d62728", lw=3.0, label="INSERT target future")
    ax.scatter(target_xy[0, 0], target_xy[0, 1], c="#d62728", s=80, marker="o", edgecolor="k", zorder=5)
    ax.scatter(target_xy[-1, 0], target_xy[-1, 1], c="#d62728", s=110, marker="*", edgecolor="k", zorder=5)
    ax.text(target_xy[0, 0], target_xy[0, 1], " INSERT start", fontsize=9, color="#d62728")
    ax.text(target_xy[-1, 0], target_xy[-1, 1], " INSERT end", fontsize=9, color="#d62728")

    colors = plt.cm.tab10(np.linspace(0, 1, max(10, len(neighbors))))
    for idx, n in enumerate(neighbors):
        c = colors[idx % len(colors)]
        iid = n["instance_id"]
        hist = _xy(n.get("history_positions_xyz", []))
        orig = _xy(n.get("original_positions_xyz", []))
        pred = _xy(n.get("predicted_positions_xyz", []))
        if len(hist):
            ax.plot(hist[:, 0], hist[:, 1], color=c, ls=":", lw=1.6, alpha=0.8)
            ax.scatter(hist[-1, 0], hist[-1, 1], color=c, s=35, marker="s", edgecolor="k", zorder=4)
            ax.text(hist[-1, 0], hist[-1, 1], f" id{iid}", fontsize=9, color=c)
        if len(orig):
            ax.plot(orig[:, 0], orig[:, 1], color=c, ls="--", lw=1.4, alpha=0.55)
        if len(pred):
            ax.plot(pred[:, 0], pred[:, 1], color=c, ls="-", lw=2.2, alpha=0.95, label=f"id{iid} pred")

    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "trajectory_io_overview_clear.png", dpi=220)
    plt.close(fig)

    # Distance/response summary bar chart.
    ids = [str(r["instance_id"]) for r in agent_rows]
    orig = [r["min_dist_original_m"] for r in agent_rows]
    pred = [r["min_dist_predicted_m"] for r in agent_rows]
    shift = [r["mean_response_shift_m"] for r in agent_rows]
    x = np.arange(len(ids))
    fig, ax1 = plt.subplots(figsize=(10, 5))
    width = 0.34
    ax1.bar(x - width / 2, orig, width, label="min dist original", color="#bdbdbd")
    ax1.bar(x + width / 2, pred, width, label="min dist predicted", color="#2ca02c")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ids)
    ax1.set_ylabel("min distance to insert target (m)")
    ax1.set_xlabel("neighbor instance id")
    ax1.grid(True, axis="y", alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(x, shift, color="#ff7f0e", marker="o", lw=2, label="mean response shift")
    ax2.set_ylabel("mean response shift (m)")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "neighbor_response_distances.png", dpi=220)
    plt.close(fig)


def _collect_agent_rows(forecast: dict[str, Any]) -> list[dict[str, Any]]:
    target_xy = _xy(forecast["target_agent"]["world_positions_xyz"])
    rows: list[dict[str, Any]] = []
    for n in forecast.get("neighbors", []):
        row = {
            "instance_id": n["instance_id"],
            "response_mode": n.get("response_mode", ""),
        }
        row.update(
            _path_stats(
                target_xy,
                _xy(n.get("original_positions_xyz", [])),
                _xy(n.get("predicted_positions_xyz", [])),
            )
        )
        diag = n.get("response_diagnostics", {})
        if isinstance(diag, dict):
            row["selected_mode"] = diag.get("selected_mode")
            row["mode_probability"] = diag.get("mode_probability")
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast_json", type=Path, required=True)
    parser.add_argument("--train_summary", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    forecast = json.loads(args.forecast_json.read_text())
    train_summary = _load_train_summary(args.train_summary)
    agent_rows = _collect_agent_rows(forecast)

    _write_text_reports(args.out_dir, args.forecast_json, args.train_summary, forecast, train_summary, agent_rows)
    _plot_pipeline(args.out_dir)
    _plot_trajectory_io(args.out_dir, forecast, agent_rows)

    (args.out_dir / "agent_response_summary.json").write_text(
        json.dumps(agent_rows, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
