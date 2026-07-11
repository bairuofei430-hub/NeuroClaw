from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from infer_yolo_redbull import make_contact_sheet, resolve_weights_path


@dataclass
class DepthSample:
    depth_file: str
    depth_dtype: str
    depth_mode: str
    center_depth_raw: float | None
    bbox_depth_median_raw: float | None
    bbox_depth_median_z: float | None
    pseudo_camera_xyz: list[float] | None


@dataclass
class RgbdDetection:
    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    center_uv: list[float]
    depth: DepthSample | None


@dataclass
class RejectedDetection:
    candidate: RgbdDetection
    reasons: list[str]


@dataclass
class FramePerformance:
    wall_ms: float
    preprocess_ms: float | None
    inference_ms: float | None
    postprocess_ms: float | None


@dataclass
class FrameResult:
    frame_index: int
    rgb_file: str
    depth_file: str | None
    detection_count: int
    rejected_count: int
    detections: list[RgbdDetection]
    rejected_detections: list[RejectedDetection]
    performance: FramePerformance


@dataclass
class BoxFilterConfig:
    min_conf: float
    min_box_width: float
    max_box_width: float
    min_box_height: float
    max_box_height: float
    min_box_area: float
    max_box_area: float
    min_aspect: float
    max_aspect: float
    min_u: float
    max_u: float
    min_v: float
    max_v: float
    min_depth_z: float | None
    max_depth_z: float | None


def natural_rgb_key(path: Path) -> int:
    return int(path.stem.split("_")[1])


def load_depth(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path))


def normalize_depth_value(value: float, depth: np.ndarray, mode: str, raw_depth_scale: float) -> tuple[float, str]:
    if mode == "auto":
        mode = "gray8" if depth.dtype == np.uint8 else "raw"

    if mode == "gray8":
        return float(value) / 255.0, "gray8_norm_0_1"
    if mode == "raw":
        return float(value) / raw_depth_scale, f"raw_div_{raw_depth_scale:g}"
    raise ValueError(f"Unsupported depth mode: {mode}")


def sample_depth(
    depth_path: Path | None,
    bbox_xyxy: list[float],
    center_uv: list[float],
    fx: float,
    fy: float,
    depth_mode: str,
    raw_depth_scale: float,
) -> DepthSample | None:
    if depth_path is None or not depth_path.exists():
        return None

    depth = load_depth(depth_path)
    if depth.ndim == 3:
        depth = depth[..., 0]

    h, w = depth.shape[:2]
    x0, y0, x1, y1 = bbox_xyxy
    u, v = center_uv
    uc = int(np.clip(round(u), 0, w - 1))
    vc = int(np.clip(round(v), 0, h - 1))

    # Use the central 60% of the box to avoid background around the detector edges.
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    cx0 = int(np.clip(round(x0 + 0.2 * bw), 0, w - 1))
    cx1 = int(np.clip(round(x1 - 0.2 * bw), cx0 + 1, w))
    cy0 = int(np.clip(round(y0 + 0.2 * bh), 0, h - 1))
    cy1 = int(np.clip(round(y1 - 0.2 * bh), cy0 + 1, h))
    patch = depth[cy0:cy1, cx0:cx1].astype(np.float32)
    valid_patch = patch[patch > 0]
    center_raw = float(depth[vc, uc])
    median_raw = float(np.median(valid_patch if valid_patch.size else patch))
    z, z_mode = normalize_depth_value(median_raw, depth, depth_mode, raw_depth_scale)

    px = (float(u) - w / 2.0) / fx * z
    py = (float(v) - h / 2.0) / fy * z
    return DepthSample(
        depth_file=str(depth_path),
        depth_dtype=str(depth.dtype),
        depth_mode=z_mode,
        center_depth_raw=center_raw,
        bbox_depth_median_raw=median_raw,
        bbox_depth_median_z=z,
        pseudo_camera_xyz=[float(px), float(py), float(z)],
    )


def draw_overlay(image_path: Path, detections: list[RgbdDetection], output_path: Path, perf: FramePerformance) -> None:
    image = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()

    for det in detections:
        x0, y0, x1, y1 = det.bbox_xyxy
        u, v = det.center_uv
        draw.rectangle([x0, y0, x1, y1], outline=(0, 190, 255, 255), width=3)
        draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 45, 45, 255))

        if det.depth and det.depth.pseudo_camera_xyz:
            x, y, z = det.depth.pseudo_camera_xyz
            coord_text = f"u={u:.0f},v={v:.0f},z={z:.3f}"
            xyz_text = f"xyz=({x:.3f},{y:.3f},{z:.3f})"
        else:
            coord_text = f"u={u:.0f},v={v:.0f}"
            xyz_text = "no depth"

        label = f"{det.detection_id}: {det.confidence:.2f} {coord_text}"
        text_y = max(1, y0 - 27)
        width = max(148, min(245, len(label) * 6))
        draw.rectangle([x0, text_y, x0 + width, text_y + 25], fill=(0, 0, 0, 155))
        draw.text((x0 + 2, text_y + 1), label, fill=(255, 255, 255, 255), font=font)
        draw.text((x0 + 2, text_y + 13), xyz_text, fill=(255, 255, 255, 235), font=font)

    header = f"{image_path.name} cans={len(detections)} wall={perf.wall_ms:.1f}ms"
    if perf.inference_ms is not None:
        header += f" infer={perf.inference_ms:.1f}ms"
    draw.rectangle([4, 4, 260, 24], fill=(0, 0, 0, 150))
    draw.text((10, 8), header, fill=(255, 255, 255, 255), font=font)
    Image.alpha_composite(image, overlay).convert("RGB").save(output_path, quality=92)


def filter_detection(det: RgbdDetection, cfg: BoxFilterConfig) -> list[str]:
    x0, y0, x1, y1 = det.bbox_xyxy
    u, v = det.center_uv
    width = x1 - x0
    height = y1 - y0
    area = width * height
    aspect = width / max(height, 1e-6)
    reasons: list[str] = []

    if det.confidence < cfg.min_conf:
        reasons.append(f"conf<{cfg.min_conf:g}")
    if width < cfg.min_box_width:
        reasons.append(f"width<{cfg.min_box_width:g}")
    if width > cfg.max_box_width:
        reasons.append(f"width>{cfg.max_box_width:g}")
    if height < cfg.min_box_height:
        reasons.append(f"height<{cfg.min_box_height:g}")
    if height > cfg.max_box_height:
        reasons.append(f"height>{cfg.max_box_height:g}")
    if area < cfg.min_box_area:
        reasons.append(f"area<{cfg.min_box_area:g}")
    if area > cfg.max_box_area:
        reasons.append(f"area>{cfg.max_box_area:g}")
    if aspect < cfg.min_aspect:
        reasons.append(f"aspect<{cfg.min_aspect:g}")
    if aspect > cfg.max_aspect:
        reasons.append(f"aspect>{cfg.max_aspect:g}")
    if u < cfg.min_u:
        reasons.append(f"u<{cfg.min_u:g}")
    if u > cfg.max_u:
        reasons.append(f"u>{cfg.max_u:g}")
    if v < cfg.min_v:
        reasons.append(f"v<{cfg.min_v:g}")
    if v > cfg.max_v:
        reasons.append(f"v>{cfg.max_v:g}")

    z = det.depth.bbox_depth_median_z if det.depth else None
    if z is not None and cfg.min_depth_z is not None and z < cfg.min_depth_z:
        reasons.append(f"depth_z<{cfg.min_depth_z:g}")
    if z is not None and cfg.max_depth_z is not None and z > cfg.max_depth_z:
        reasons.append(f"depth_z>{cfg.max_depth_z:g}")

    return reasons


def write_csv(results: list[FrameResult], output_path: Path) -> None:
    columns = [
        "frame_index",
        "rgb_file",
        "depth_file",
        "detection_id",
        "class_name",
        "confidence",
        "x0",
        "y0",
        "x1",
        "y1",
        "u",
        "v",
        "center_depth_raw",
        "bbox_depth_median_raw",
        "bbox_depth_median_z",
        "pseudo_x",
        "pseudo_y",
        "pseudo_z",
        "wall_ms",
        "preprocess_ms",
        "inference_ms",
        "postprocess_ms",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for frame in results:
            for det in frame.detections:
                x0, y0, x1, y1 = det.bbox_xyxy
                u, v = det.center_uv
                depth = det.depth
                xyz = depth.pseudo_camera_xyz if depth and depth.pseudo_camera_xyz else [None, None, None]
                writer.writerow(
                    {
                        "frame_index": frame.frame_index,
                        "rgb_file": frame.rgb_file,
                        "depth_file": frame.depth_file,
                        "detection_id": det.detection_id,
                        "class_name": det.class_name,
                        "confidence": det.confidence,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "u": u,
                        "v": v,
                        "center_depth_raw": depth.center_depth_raw if depth else None,
                        "bbox_depth_median_raw": depth.bbox_depth_median_raw if depth else None,
                        "bbox_depth_median_z": depth.bbox_depth_median_z if depth else None,
                        "pseudo_x": xyz[0],
                        "pseudo_y": xyz[1],
                        "pseudo_z": xyz[2],
                        "wall_ms": frame.performance.wall_ms,
                        "preprocess_ms": frame.performance.preprocess_ms,
                        "inference_ms": frame.performance.inference_ms,
                        "postprocess_ms": frame.performance.postprocess_ms,
                    }
                )


def summarize_performance(results: list[FrameResult]) -> dict[str, float | int | list[int]]:
    counts = [r.detection_count for r in results]
    wall = np.asarray([r.performance.wall_ms for r in results], dtype=float)
    infer = np.asarray(
        [r.performance.inference_ms for r in results if r.performance.inference_ms is not None],
        dtype=float,
    )
    summary: dict[str, float | int | list[int]] = {
        "frame_count": len(results),
        "total_detection_count": int(sum(counts)),
        "detection_counts": counts,
        "wall_ms_mean": float(wall.mean()) if wall.size else 0.0,
        "wall_ms_median": float(np.median(wall)) if wall.size else 0.0,
        "wall_ms_min": float(wall.min()) if wall.size else 0.0,
        "wall_ms_max": float(wall.max()) if wall.size else 0.0,
        "wall_fps_mean": float(1000.0 / wall.mean()) if wall.size and wall.mean() > 0 else 0.0,
    }
    if infer.size:
        summary.update(
            {
                "model_inference_ms_mean": float(infer.mean()),
                "model_inference_ms_median": float(np.median(infer)),
                "model_inference_ms_min": float(infer.min()),
                "model_inference_ms_max": float(infer.max()),
            }
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO Red Bull can inference with paired depth coordinate sampling.")
    parser.add_argument("--weights", type=Path, default=Path("runs/redbull_yolo/yolo11n_all_cans/weights/best.pt"))
    parser.add_argument("--record-dir", type=Path, default=Path("record_20260711_171516"))
    parser.add_argument("--output-dir", type=Path, default=Path("yolo_rgbd_inference_171516"))
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--filter-min-conf", type=float, default=0.45)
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
    parser.add_argument("--min-depth-z", type=float, default=0.04)
    parser.add_argument("--max-depth-z", type=float, default=0.35)
    parser.add_argument("--fx", type=float, default=600.0)
    parser.add_argument("--fy", type=float, default=600.0)
    parser.add_argument("--depth-mode", choices=["auto", "gray8", "raw"], default="auto")
    parser.add_argument("--raw-depth-scale", type=float, default=1000.0)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root))

    import torch
    from ultralytics import YOLO

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    weights_path = resolve_weights_path(args.weights)
    model = YOLO(str(weights_path))
    image_paths = sorted(args.record_dir.glob("rgb_*.jpg"), key=natural_rgb_key)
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

    results: list[FrameResult] = []
    overlay_paths: list[Path] = []
    for image_path in image_paths:
        frame_index = natural_rgb_key(image_path)
        depth_path = args.record_dir / f"depth_{frame_index}.jpg"
        if not depth_path.exists():
            depth_path = None

        started = time.perf_counter()
        prediction = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=device,
            verbose=False,
        )[0]
        wall_ms = (time.perf_counter() - started) * 1000.0

        names = prediction.names
        detections: list[RgbdDetection] = []
        rejected_detections: list[RejectedDetection] = []
        if prediction.boxes is not None:
            boxes = prediction.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            order = np.argsort(xyxy[:, 0]) if len(xyxy) else []
            for candidate_number, idx in enumerate(order, start=1):
                x0, y0, x1, y1 = [float(v) for v in xyxy[idx]]
                center_uv = [float((x0 + x1) / 2.0), float((y0 + y1) / 2.0)]
                depth_sample = sample_depth(
                    depth_path=depth_path,
                    bbox_xyxy=[x0, y0, x1, y1],
                    center_uv=center_uv,
                    fx=args.fx,
                    fy=args.fy,
                    depth_mode=args.depth_mode,
                    raw_depth_scale=args.raw_depth_scale,
                )
                class_id = int(cls[idx])
                candidate = RgbdDetection(
                    detection_id=candidate_number,
                    class_id=class_id,
                    class_name=str(names.get(class_id, class_id)),
                    confidence=float(conf[idx]),
                    bbox_xyxy=[x0, y0, x1, y1],
                    center_uv=center_uv,
                    depth=depth_sample,
                )
                reasons = filter_detection(candidate, filter_config)
                if reasons:
                    rejected_detections.append(RejectedDetection(candidate=candidate, reasons=reasons))
                    continue
                candidate.detection_id = len(detections) + 1
                detections.append(candidate)

        speed = prediction.speed or {}
        performance = FramePerformance(
            wall_ms=float(wall_ms),
            preprocess_ms=float(speed["preprocess"]) if "preprocess" in speed else None,
            inference_ms=float(speed["inference"]) if "inference" in speed else None,
            postprocess_ms=float(speed["postprocess"]) if "postprocess" in speed else None,
        )
        frame_result = FrameResult(
            frame_index=frame_index,
            rgb_file=str(image_path),
            depth_file=str(depth_path) if depth_path else None,
            detection_count=len(detections),
            rejected_count=len(rejected_detections),
            detections=detections,
            rejected_detections=rejected_detections,
            performance=performance,
        )
        results.append(frame_result)

        overlay_path = args.output_dir / f"rgb_{frame_index}_rgbd_pred.jpg"
        draw_overlay(image_path, detections, overlay_path, performance)
        overlay_paths.append(overlay_path)

    make_contact_sheet(overlay_paths, args.output_dir / "contact_sheet.jpg")
    write_csv(results, args.output_dir / "detections.csv")

    summary = {
        "weights": str(weights_path),
        "record_dir": str(args.record_dir),
        "output_dir": str(args.output_dir),
        "camera": "G1 left hand RGB-D camera",
        "confidence_threshold": args.conf,
        "iou_threshold": args.iou,
        "imgsz": args.imgsz,
        "fx": args.fx,
        "fy": args.fy,
        "filter_config": asdict(filter_config),
        "depth_note": "For 8-bit depth JPG files, bbox_depth_median_z and pseudo_camera_xyz are normalized debug coordinates, not metric 3D points.",
        "performance_summary": summarize_performance(results),
        "frames": [asdict(result) for result in results],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    perf = summary["performance_summary"]
    print(f"Processed {perf['frame_count']} frames. Detection counts: {perf['detection_counts']}")
    print(
        "Wall time ms mean/median/min/max: "
        f"{perf['wall_ms_mean']:.1f}/{perf['wall_ms_median']:.1f}/"
        f"{perf['wall_ms_min']:.1f}/{perf['wall_ms_max']:.1f}"
    )
    if "model_inference_ms_mean" in perf:
        print(
            "Model inference ms mean/median/min/max: "
            f"{perf['model_inference_ms_mean']:.1f}/{perf['model_inference_ms_median']:.1f}/"
            f"{perf['model_inference_ms_min']:.1f}/{perf['model_inference_ms_max']:.1f}"
        )
    print(f"Wrote RGB-D inference outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
