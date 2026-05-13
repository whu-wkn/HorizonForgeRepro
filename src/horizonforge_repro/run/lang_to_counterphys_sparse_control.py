import argparse
import json
import os
from copy import deepcopy
from typing import Optional


DEFAULT_BASE_PROTOCOL = {
    "traj_type": "front_center_interp",
    "target_frames": 60,
    "fps": 24,
    "anchor_instance_id": 1,
    "insert_world_offset": [0.0, 0.0, 0.0],
    "neighbor_top_k": 5,
    "interaction_radius_m": 8.0,
    "max_neighbor_slowdown": 0.65,
    "neighbor_safe_distance_m": 4.5,
    "neighbor_release_distance_m": 5.0,
    "neighbor_resume_speedup": 1.75,
    "sparse_waypoints": [
        {"frame": 0, "local_offset_xyz": [-8.0, 3.0, 0.0]},
        {"frame": 30, "local_offset_xyz": [-11.75, 3.0, 0.0]},
        {"frame": 59, "local_offset_xyz": [-15.375, 3.0, 0.0]},
    ],
}


COLOR_ALIASES = {
    "white": ["white", "白色", "白"],
    "black": ["black", "黑色", "黑"],
    "silver": ["silver", "gray", "grey", "银色", "灰色"],
    "red": ["red", "红色", "红"],
    "blue": ["blue", "蓝色", "蓝"],
    "yellow": ["yellow", "黄色", "黄"],
    "green": ["green", "绿色", "绿"],
    "pink": ["pink", "粉色", "粉"],
}

VEHICLE_ALIASES = {
    "sedan": ["sedan", "轿车", "小轿车"],
    "suv": ["suv", "越野车"],
    "truck": ["truck", "卡车"],
    "delivery_truck": ["delivery truck", "货车", "厢式货车", "配送车"],
    "sports_car": ["sports car", "跑车"],
    "bus": ["bus", "公交车", "巴士"],
}


def _load_base_protocol(path: Optional[str]) -> dict:
    if not path:
        return deepcopy(DEFAULT_BASE_PROTOCOL)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _detect_token(text: str, alias_map: dict[str, list[str]], default: str) -> str:
    lower = text.lower()
    for key, aliases in alias_map.items():
        if any(alias in lower for alias in aliases):
            return key
    return default


def _parse_behavior(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ["左变道", "变道到左", "lane change left", "change to the left lane"]):
        return "lane_change_left"
    if any(k in lower for k in ["右变道", "变道到右", "lane change right", "change to the right lane"]):
        return "lane_change_right"
    if any(k in lower for k in ["左转", "turn left"]):
        return "turn_left"
    if any(k in lower for k in ["右转", "turn right"]):
        return "turn_right"
    return "go_straight"


def _parse_speed(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ["加速", "accelerate", "faster", "快一点"]):
        return "accelerate"
    if any(k in lower for k in ["减速", "slow down", "slower", "慢一点", "刹车"]):
        return "decelerate"
    return "keep"


def _build_waypoints(behavior: str, speed_profile: str) -> list[dict]:
    start = [-8.0, 3.0, 0.0]
    mid = [-11.75, 3.0, 0.0]
    end = [-15.375, 3.0, 0.0]

    if speed_profile == "accelerate":
        mid[0] = -12.5
        end[0] = -17.0
    elif speed_profile == "decelerate":
        mid[0] = -10.8
        end[0] = -12.6

    if behavior == "lane_change_left":
        mid[1] = 4.0
        end[1] = 5.2
    elif behavior == "lane_change_right":
        mid[1] = 2.0
        end[1] = 1.0
    elif behavior == "turn_left":
        mid[0], mid[1] = -10.5, 4.2
        end[0], end[1] = -10.0, 8.5
    elif behavior == "turn_right":
        mid[0], mid[1] = -10.5, 1.8
        end[0], end[1] = -10.0, -2.5

    return [
        {"frame": 0, "local_offset_xyz": start},
        {"frame": 30, "local_offset_xyz": mid},
        {"frame": 59, "local_offset_xyz": end},
    ]


def _infer_response_hint(behavior: str, speed_profile: str) -> str:
    if behavior in {"turn_left", "turn_right"}:
        return "neighbors_should_yield"
    if speed_profile == "decelerate":
        return "neighbors_can_follow"
    return "neighbors_should_adapt"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a language prompt into CounterPhys sparse-control protocol JSON."
    )
    parser.add_argument("--text", required=True, help="Language instruction in Chinese or English.")
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--base_protocol_json", default=None)
    parser.add_argument("--anchor_instance_id", type=int, default=None)
    parser.add_argument("--target_frames", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    args = parser.parse_args()

    protocol = _load_base_protocol(args.base_protocol_json)
    text = args.text.strip()

    color = _detect_token(text, COLOR_ALIASES, default="white")
    vehicle_type = _detect_token(text, VEHICLE_ALIASES, default="sedan")
    behavior = _parse_behavior(text)
    speed_profile = _parse_speed(text)
    response_hint = _infer_response_hint(behavior, speed_profile)

    if args.anchor_instance_id is not None:
        protocol["anchor_instance_id"] = int(args.anchor_instance_id)
    if args.target_frames is not None:
        protocol["target_frames"] = int(args.target_frames)
    if args.fps is not None:
        protocol["fps"] = int(args.fps)

    protocol["language_prompt"] = text
    protocol["parsed_intent"] = {
        "task": "vehicle_insertion",
        "vehicle_color": color,
        "vehicle_type": vehicle_type,
        "behavior": behavior,
        "speed_profile": speed_profile,
        "response_hint": response_hint,
    }
    protocol["vehicle_text_prompt"] = f"{color} {vehicle_type}".replace("_", " ")
    protocol["sparse_waypoints"] = _build_waypoints(
        behavior=behavior,
        speed_profile=speed_profile,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2, ensure_ascii=False)

    print(f"[ok] wrote {args.out_json}")
    print(json.dumps(protocol["parsed_intent"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
