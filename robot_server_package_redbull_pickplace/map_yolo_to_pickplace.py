from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class MappedDetection:
    frame_index: int
    detection_id: int
    confidence: float
    center_uv: list[float]
    bbox_xyxy: list[float]
    camera_xyz: list[float]
    base_xyz: list[float]


@dataclass
class PickPlaceRequest:
    frame_index: int
    pick_detection: MappedDetection
    support_detection: MappedDetection
    pick_pose: list[float]
    place_pose: list[float]
    support_center_base: list[float]
    desired_place_center_base: list[float]
    notes: list[str]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_frame(summary: dict, frame_index: int) -> dict:
    for frame in summary["frames"]:
        if int(frame["frame_index"]) == frame_index:
            return frame
    raise ValueError(f"Frame {frame_index} not found in {summary.get('record_dir', 'summary')}")


def find_detection(frame: dict, detection_id: int) -> dict:
    for det in frame["detections"]:
        if int(det["detection_id"]) == detection_id:
            return det
    available = [det["detection_id"] for det in frame["detections"]]
    raise ValueError(f"Detection id {detection_id} not found in frame {frame['frame_index']}; available={available}")


def camera_point_from_detection(det: dict, cfg: dict) -> tuple[list[float], list[str]]:
    notes: list[str] = []
    depth = det.get("depth")
    if not depth:
        raise ValueError(f"Detection {det['detection_id']} has no depth sample")

    depth_mode = str(depth.get("depth_mode", ""))
    z = depth.get("bbox_depth_median_z")
    if z is None:
        raise ValueError(f"Detection {det['detection_id']} has no bbox_depth_median_z")

    if "gray8" in depth_mode and not cfg.get("allow_non_metric_depth", False):
        raise ValueError(
            "Depth is an 8-bit visualization value, not metric depth. "
            "Use raw 16UC1 depth from get_depth_data() or set allow_non_metric_depth=true for dry-run only."
        )
    if "gray8" in depth_mode:
        notes.append("Using non-metric gray8 normalized depth; output base poses are for dry-run/debug only.")

    intr = cfg["intrinsics"]
    fx = float(intr["fx"])
    fy = float(intr["fy"])
    cx = float(intr.get("cx", 320.0))
    cy = float(intr.get("cy", 180.0))
    u, v = [float(x) for x in det["center_uv"]]
    z = float(z)
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    return [float(x), float(y), float(z)], notes


def transform_point(matrix: list[list[float]], point_xyz: list[float]) -> list[float]:
    t = np.asarray(matrix, dtype=float)
    if t.shape != (4, 4):
        raise ValueError(f"camera_to_base must be 4x4, got {t.shape}")
    p = np.asarray([point_xyz[0], point_xyz[1], point_xyz[2], 1.0], dtype=float)
    out = t @ p
    return [float(out[0]), float(out[1]), float(out[2])]


def add_vec(a: list[float], b: list[float]) -> list[float]:
    return [float(a[i] + b[i]) for i in range(3)]


def assert_workspace(point: list[float], cfg: dict, label: str) -> None:
    limits = cfg.get("workspace_limits_base")
    if not limits:
        return
    axes = ["x", "y", "z"]
    for i, axis in enumerate(axes):
        lo, hi = [float(v) for v in limits[axis]]
        if not (lo <= point[i] <= hi):
            raise ValueError(f"{label} {axis}={point[i]:.4f} outside workspace [{lo}, {hi}]")


def map_detection(frame: dict, det: dict, cfg: dict) -> tuple[MappedDetection, list[str]]:
    camera_xyz, notes = camera_point_from_detection(det, cfg)
    base_xyz = transform_point(cfg["camera_to_base"], camera_xyz)
    assert_workspace(base_xyz, cfg, f"detection {det['detection_id']} base point")
    return (
        MappedDetection(
            frame_index=int(frame["frame_index"]),
            detection_id=int(det["detection_id"]),
            confidence=float(det["confidence"]),
            center_uv=[float(x) for x in det["center_uv"]],
            bbox_xyxy=[float(x) for x in det["bbox_xyxy"]],
            camera_xyz=camera_xyz,
            base_xyz=base_xyz,
        ),
        notes,
    )


def build_request(summary: dict, cfg: dict, frame_index: int, pick_id: int, support_id: int) -> PickPlaceRequest:
    frame = find_frame(summary, frame_index)
    pick_det = find_detection(frame, pick_id)
    support_det = find_detection(frame, support_id)
    pick, pick_notes = map_detection(frame, pick_det, cfg)
    support, support_notes = map_detection(frame, support_det, cfg)

    orientation = [float(x) for x in cfg.get("tcp_orientation_xyzw", [0.0, 0.0, 0.0, 1.0])]
    if len(orientation) != 4:
        raise ValueError("tcp_orientation_xyzw must contain 4 values")

    pick_tcp_offset = [float(x) for x in cfg.get("pick_tcp_offset_base", [0.0, 0.0, 0.0])]
    place_tcp_offset = [float(x) for x in cfg.get("place_tcp_offset_base", [0.0, 0.0, 0.0])]
    can_height = float(cfg.get("can_height_m", 0.135))

    pick_tcp_xyz = add_vec(pick.base_xyz, pick_tcp_offset)
    desired_place_center = add_vec(support.base_xyz, [0.0, 0.0, can_height])
    place_tcp_xyz = add_vec(desired_place_center, place_tcp_offset)
    assert_workspace(pick_tcp_xyz, cfg, "pick_pose")
    assert_workspace(place_tcp_xyz, cfg, "place_pose")

    return PickPlaceRequest(
        frame_index=frame_index,
        pick_detection=pick,
        support_detection=support,
        pick_pose=pick_tcp_xyz + orientation,
        place_pose=place_tcp_xyz + orientation,
        support_center_base=support.base_xyz,
        desired_place_center_base=desired_place_center,
        notes=pick_notes + support_notes,
    )


def maybe_execute(request: PickPlaceRequest) -> None:
    module_dir = Path(__file__).resolve().parent / "pickplace" / "pickplace"
    sys.path.insert(0, str(module_dir))
    from pick_place_api import pick_and_place, robot_initialize, robot_shutdown

    if not robot_initialize():
        raise RuntimeError("robot_initialize() failed")
    try:
        pick_and_place(request.pick_pose, request.place_pose)
    finally:
        robot_shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pick_and_place(pick_pose, place_pose) inputs from YOLO RGB-D detections.")
    parser.add_argument("--summary", type=Path, default=Path("yolo_rgbd_inference_171516_conf045/summary.json"))
    parser.add_argument("--mapping", type=Path, default=Path("pickplace_mapping.example.json"))
    parser.add_argument("--frame-index", type=int, required=True)
    parser.add_argument("--pick-id", type=int, required=True, help="Detection id to grasp.")
    parser.add_argument("--support-id", type=int, required=True, help="Detection id to stack/place onto.")
    parser.add_argument("--output", type=Path, default=Path("pickplace_request.json"))
    parser.add_argument("--execute", action="store_true", help="Actually call pick_and_place on the robot. Default is dry-run JSON only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = load_json(args.summary)
    cfg = load_json(args.mapping)
    request = build_request(summary, cfg, args.frame_index, args.pick_id, args.support_id)
    args.output.write_text(json.dumps(asdict(request), indent=2), encoding="utf-8")
    print(json.dumps(asdict(request), indent=2))
    print(f"Wrote pick/place request to {args.output}")
    if args.execute:
        maybe_execute(request)


if __name__ == "__main__":
    main()
