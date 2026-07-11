from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class YoloDetection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    center_uv: list[float]


@dataclass
class FrameInference:
    image: str
    detection_count: int
    detections: list[YoloDetection]


def natural_rgb_key(path: Path) -> int:
    return int(path.stem.split("_")[1])


def make_contact_sheet(paths: list[Path], output_path: Path, cols: int = 3) -> None:
    if not paths:
        return
    thumbs = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        img.thumbnail((360, 205), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (360, 205), (18, 18, 18))
        canvas.paste(img, ((360 - img.width) // 2, (205 - img.height) // 2))
        thumbs.append(canvas)

    rows = int(np.ceil(len(thumbs) / cols))
    sheet = Image.new("RGB", (cols * 360, rows * 205), (18, 18, 18))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % cols) * 360, (i // cols) * 205))
    sheet.save(output_path, quality=92)


def draw_detections(image_path: Path, detections: list[YoloDetection], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()

    for i, det in enumerate(detections, start=1):
        x0, y0, x1, y1 = det.bbox_xyxy
        u, v = det.center_uv
        draw.rectangle([x0, y0, x1, y1], outline=(0, 190, 255, 255), width=3)
        draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 45, 45, 255))
        label = f"{i}: {det.class_name} {det.confidence:.2f}"
        tw = max(90, len(label) * 6)
        text_y = max(1, y0 - 15)
        draw.rectangle([x0, text_y, x0 + tw, text_y + 13], fill=(0, 0, 0, 150))
        draw.text((x0 + 2, text_y + 1), label, fill=(255, 255, 255, 255), font=font)
        draw.text((u + 5, v + 3), f"({u:.0f},{v:.0f})", fill=(255, 255, 255, 235), font=font)

    draw.rectangle([4, 4, 170, 23], fill=(0, 0, 0, 150))
    draw.text((10, 8), f"{image_path.name} cans={len(detections)}", fill=(255, 255, 255, 255), font=font)
    Image.alpha_composite(image, overlay).convert("RGB").save(output_path, quality=92)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO Red Bull can inference on recorded RGB frames.")
    parser.add_argument("--weights", type=Path, default=Path("runs/redbull_yolo/yolo11n_all_cans/weights/best.pt"))
    parser.add_argument("--record-dir", type=Path, default=Path("record_20260711_145510"))
    parser.add_argument("--output-dir", type=Path, default=Path("yolo_redbull_inference"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def resolve_weights_path(path: Path) -> Path:
    if path.exists():
        return path
    legacy = Path("runs/detect") / path
    if legacy.exists():
        return legacy
    return path


def main() -> None:
    project_root = Path(__file__).resolve().parent
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root / ".ultralytics"))

    import torch
    from ultralytics import YOLO

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    image_paths = sorted(args.record_dir.glob("rgb_*.jpg"), key=natural_rgb_key)
    weights_path = resolve_weights_path(args.weights)
    model = YOLO(str(weights_path))

    summaries: list[FrameInference] = []
    overlay_paths: list[Path] = []
    for image_path in image_paths:
        results = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=device,
            verbose=False,
        )
        names = results[0].names
        detections: list[YoloDetection] = []
        if results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()
            order = np.argsort(xyxy[:, 0]) if len(xyxy) else []
            for idx in order:
                x0, y0, x1, y1 = [float(v) for v in xyxy[idx]]
                class_id = int(cls[idx])
                detections.append(
                    YoloDetection(
                        class_id=class_id,
                        class_name=str(names.get(class_id, class_id)),
                        confidence=float(conf[idx]),
                        bbox_xyxy=[x0, y0, x1, y1],
                        center_uv=[float((x0 + x1) / 2.0), float((y0 + y1) / 2.0)],
                    )
                )

        output_path = args.output_dir / f"{image_path.stem}_pred.jpg"
        draw_detections(image_path, detections, output_path)
        overlay_paths.append(output_path)
        summaries.append(
            FrameInference(
                image=str(image_path),
                detection_count=len(detections),
                detections=detections,
            )
        )

    make_contact_sheet(overlay_paths, args.output_dir / "contact_sheet.jpg")
    summary = {
        "weights": str(weights_path),
        "record_dir": str(args.record_dir),
        "output_dir": str(args.output_dir),
        "confidence_threshold": args.conf,
        "iou_threshold": args.iou,
        "frames": [asdict(frame) for frame in summaries],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    counts = [frame.detection_count for frame in summaries]
    print(f"Processed {len(summaries)} images. Detection counts: {counts}")
    print(f"Wrote overlays to {args.output_dir}")


if __name__ == "__main__":
    main()
