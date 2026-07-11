from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from infer_yolo_redbull import resolve_weights_path
from infer_yolo_redbull_rgbd import (
    BoxFilterConfig,
    DepthSample,
    FramePerformance,
    RgbdDetection,
    RejectedDetection,
    filter_detection,
)
from map_yolo_to_pickplace import build_request, load_json


def decode_rgb_image(image_data: dict) -> np.ndarray:
    if image_data["format"] != "rgb8":
        raise ValueError(f"Unsupported RGB image format: {image_data['format']}")
    nparr = np.frombuffer(image_data["data"], np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode RGB image")
    return img


def decode_depth_image(depth_data: dict) -> np.ndarray:
    if depth_data["format"] != "16UC1":
        raise ValueError(f"Unsupported depth image format: {depth_data['format']}")
    depth = np.frombuffer(depth_data["data"], dtype=np.uint16).copy()
    depth = depth.reshape((depth_data["height"], depth_data["width"]))
    return depth.astype(np.float32) / float(depth_data["depth_scale"])


def sample_depth_array(
    depth_m: np.ndarray,
    bbox_xyxy: list[float],
    center_uv: list[float],
    fx: float,
    fy: float,
) -> DepthSample:
    h, w = depth_m.shape[:2]
    x0, y0, x1, y1 = bbox_xyxy
    u, v = center_uv
    uc = int(np.clip(round(u), 0, w - 1))
    vc = int(np.clip(round(v), 0, h - 1))

    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    cx0 = int(np.clip(round(x0 + 0.2 * bw), 0, w - 1))
    cx1 = int(np.clip(round(x1 - 0.2 * bw), cx0 + 1, w))
    cy0 = int(np.clip(round(y0 + 0.2 * bh), 0, h - 1))
    cy1 = int(np.clip(round(y1 - 0.2 * bh), cy0 + 1, h))
    patch = depth_m[cy0:cy1, cx0:cx1].astype(np.float32)
    valid_patch = patch[patch > 0]
    median_m = float(np.median(valid_patch if valid_patch.size else patch))
    center_m = float(depth_m[vc, uc])
    px = (float(u) - w / 2.0) / fx * median_m
    py = (float(v) - h / 2.0) / fy * median_m
    return DepthSample(
        depth_file="live_sdk_depth",
        depth_dtype=str(depth_m.dtype),
        depth_mode="metric_m",
        center_depth_raw=center_m,
        bbox_depth_median_raw=median_m,
        bbox_depth_median_z=median_m,
        pseudo_camera_xyz=[float(px), float(py), float(median_m)],
    )


def run_model(
    model,
    rgb_bgr: np.ndarray,
    depth_m: np.ndarray,
    args: argparse.Namespace,
    filter_config: BoxFilterConfig,
) -> tuple[list[RgbdDetection], list[RejectedDetection], FramePerformance]:
    started = time.perf_counter()
    prediction = model.predict(
        source=rgb_bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        verbose=False,
    )[0]
    wall_ms = (time.perf_counter() - started) * 1000.0
    speed = prediction.speed or {}
    perf = FramePerformance(
        wall_ms=float(wall_ms),
        preprocess_ms=float(speed["preprocess"]) if "preprocess" in speed else None,
        inference_ms=float(speed["inference"]) if "inference" in speed else None,
        postprocess_ms=float(speed["postprocess"]) if "postprocess" in speed else None,
    )

    names = prediction.names
    detections: list[RgbdDetection] = []
    rejected: list[RejectedDetection] = []
    if prediction.boxes is None:
        return detections, rejected, perf

    boxes = prediction.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    order = np.argsort(xyxy[:, 0]) if len(xyxy) else []
    for candidate_id, idx in enumerate(order, start=1):
        x0, y0, x1, y1 = [float(v) for v in xyxy[idx]]
        center_uv = [float((x0 + x1) / 2.0), float((y0 + y1) / 2.0)]
        depth_sample = sample_depth_array(depth_m, [x0, y0, x1, y1], center_uv, args.fx, args.fy)
        class_id = int(cls[idx])
        candidate = RgbdDetection(
            detection_id=candidate_id,
            class_id=class_id,
            class_name=str(names.get(class_id, class_id)),
            confidence=float(conf[idx]),
            bbox_xyxy=[x0, y0, x1, y1],
            center_uv=center_uv,
            depth=depth_sample,
        )
        reasons = filter_detection(candidate, filter_config)
        if reasons:
            rejected.append(RejectedDetection(candidate=candidate, reasons=reasons))
            continue
        candidate.detection_id = len(detections) + 1
        detections.append(candidate)

    return detections, rejected, perf


def make_single_frame_summary(
    detections: list[RgbdDetection],
    rejected: list[RejectedDetection],
    perf: FramePerformance,
) -> dict:
    return {
        "record_dir": "live_sdk",
        "frames": [
            {
                "frame_index": 0,
                "rgb_file": "live_sdk_rgb",
                "depth_file": "live_sdk_depth",
                "detection_count": len(detections),
                "rejected_count": len(rejected),
                "detections": [asdict(det) for det in detections],
                "rejected_detections": [asdict(det) for det in rejected],
                "performance": asdict(perf),
            }
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live G1 left-hand RGB-D YOLO detection to pickplace pose pipeline.")
    parser.add_argument("--weights", type=Path, default=Path("runs/redbull_yolo/yolo11n_all_cans/weights/best.pt"))
    parser.add_argument("--mapping", type=Path, default=Path("pickplace_mapping.example.json"))
    parser.add_argument("--pick-id", type=int, required=True)
    parser.add_argument("--support-id", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("live_pickplace_request.json"))
    parser.add_argument("--execute", action="store_true", help="Actually call pick_and_place after building poses.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--filter-min-conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-box-width", type=float, default=18.0)
    parser.add_argument("--max-box-width", type=float, default=95.0)
    parser.add_argument("--min-box-height", type=float, default=22.0)
    parser.add_argument("--max-box-height", type=float, default=110.0)
    parser.add_argument("--min-box-area", type=float, default=450.0)
    parser.add_argument("--max-box-area", type=float, default=8500.0)
    parser.add_argument("--min-aspect", type=float, default=0.28)
    parser.add_argument("--max-aspect", type=float, default=1.25)
    parser.add_argument("--min-u", type=float, default=0.0)
    parser.add_argument("--max-u", type=float, default=640.0)
    parser.add_argument("--min-v", type=float, default=0.0)
    parser.add_argument("--max-v", type=float, default=360.0)
    parser.add_argument("--min-depth-z", type=float, default=0.20)
    parser.add_argument("--max-depth-z", type=float, default=1.50)
    return parser.parse_args()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root))
    pickplace_dir = project_root / "pickplace" / "pickplace"
    sys.path.insert(0, str(pickplace_dir))

    from galbot_sdk.g1 import SensorType
    from pick_place_api import pick_and_place, robot, robot_initialize, robot_shutdown
    from ultralytics import YOLO

    args = parse_args()
    filter_config = BoxFilterConfig(
        min_conf=args.filter_min_conf,
        min_box_width=args.min_box_width,
        max_box_width=args.max_box_width,
        min_box_height=args.min_box_height,
        max_box_height=args.max_box_height,
        min_box_area=args.min_box_area,
        max_box_area=args.max_box_area,
        min_aspect=args.min_aspect,
        max_aspect=args.max_aspect,
        min_u=args.min_u,
        max_u=args.max_u,
        min_v=args.min_v,
        max_v=args.max_v,
        min_depth_z=args.min_depth_z,
        max_depth_z=args.max_depth_z,
    )

    enable_sensor_set = {SensorType.LEFT_ARM_CAMERA, SensorType.LEFT_ARM_DEPTH_CAMERA}
    if not robot_initialize(enable_sensor_set):
        raise RuntimeError("robot_initialize(enable_sensor_set) failed")

    try:
        rgb_data = robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA)
        depth_data = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
        if not rgb_data:
            raise RuntimeError("No RGB data from LEFT_ARM_CAMERA")
        if not depth_data or "data" not in depth_data:
            raise RuntimeError("No depth data from LEFT_ARM_DEPTH_CAMERA")

        rgb_bgr = decode_rgb_image(rgb_data)
        depth_m = decode_depth_image(depth_data)

        model = YOLO(str(resolve_weights_path(args.weights)))
        detections, rejected, perf = run_model(model, rgb_bgr, depth_m, args, filter_config)
        summary = make_single_frame_summary(detections, rejected, perf)
        cfg = load_json(args.mapping)
        request = build_request(summary, cfg, frame_index=0, pick_id=args.pick_id, support_id=args.support_id)
        args.output.write_text(
            json.dumps(
                {
                    "filter_config": asdict(filter_config),
                    "detections": [asdict(det) for det in detections],
                    "rejected_detections": [asdict(det) for det in rejected],
                    "pickplace_request": asdict(request),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(json.dumps(asdict(request), indent=2))
        print(f"Wrote live pick/place request to {args.output}")
        if args.execute:
            pick_and_place(request.pick_pose, request.place_pose)
    finally:
        robot_shutdown()


if __name__ == "__main__":
    main()
