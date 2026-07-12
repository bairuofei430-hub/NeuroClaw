"""
YOLO 推理专用脚本（不操作机器人）
==================================
读取 /userdata/rgb_capture.jpg 和 /userdata/depth_raw.npy + rgbd_meta.json，
运行 YOLO 推理，将检测框 + 相机系 3D 坐标写入 /userdata/detection_results.json。

由 g1_auto_stack.py 内部调用 — 不涉及任何机器人 SDK 操作。

用法:
    /home/galbot/miniconda3/envs/yolo/bin/python3 /userdata/g1_yolo_infer_only.py
"""

import json
import os
import sys

import cv2
import numpy as np

YOLO_WEIGHTS = "/userdata/yo/best.pt"
CONF_THRESHOLD = 0.75
RGB_PATH = "/userdata/rgb_capture.jpg"
DEPTH_NPY_PATH = "/userdata/depth_raw.npy"
RGBD_META_PATH = "/userdata/rgbd_meta.json"
RESULTS_PATH = "/userdata/detection_results.json"


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not available, activate conda env 'yolo'")
        sys.exit(1)

    print("[YOLO] 加载模型...")
    model = YOLO(YOLO_WEIGHTS)
    print(f"[YOLO] 类别: {model.names}")

    # ------------------------------------------------------------------
    # 加载 RGB
    # ------------------------------------------------------------------
    if not os.path.exists(RGB_PATH):
        print(f"[ERROR] No RGB image at {RGB_PATH}")
        sys.exit(1)
    rgb_img = cv2.imread(RGB_PATH)
    if rgb_img is None:
        print(f"[ERROR] Failed to read RGB image")
        sys.exit(1)
    H, W = rgb_img.shape[:2]
    print(f"[YOLO] RGB: {W}x{H}")

    # ------------------------------------------------------------------
    # 加载深度 + 内参
    # ------------------------------------------------------------------
    depth_img_raw = None
    fx = fy = cx = cy = None

    if os.path.exists(DEPTH_NPY_PATH) and os.path.exists(RGBD_META_PATH):
        depth_img_raw = np.load(DEPTH_NPY_PATH)  # float32, meters
        with open(RGBD_META_PATH, "r") as f:
            meta = json.load(f)
        K = meta.get("K")
        if K:
            fx, fy, cx, cy = K[0], K[4], K[2], K[5]
        print(f"[YOLO] Depth: {depth_img_raw.shape[1]}x{depth_img_raw.shape[0]}")
        if K:
            print(f"[YOLO] K: fx={fx:.4f}, fy={fy:.4f}, cx={cx:.4f}, cy={cy:.4f}")

    # ------------------------------------------------------------------
    # YOLO 推理
    # ------------------------------------------------------------------
    print(f"[YOLO] 推理中 (conf≥{CONF_THRESHOLD})...")
    results = model(rgb_img, conf=CONF_THRESHOLD)

    dets = results[0].boxes
    detections_list = []

    if dets is not None and len(dets) > 0:
        boxes = dets.xyxy.cpu().numpy()
        confs = dets.conf.cpu().numpy()
        clses = dets.cls.cpu().numpy().astype(int)
        names = results[0].names

        for i in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes[i])
            cx_px = (x1 + x2) // 2
            cy_px = (y1 + y2) // 2
            conf = float(confs[i])
            cls_id = int(clses[i])

            # 相机系 3D 点（检测中心）
            camera_3d = None
            if depth_img_raw is not None and fx is not None:
                dh, dw = depth_img_raw.shape
                u, v = cx_px, cy_px
                if 0 <= u < dw and 0 <= v < dh:
                    Z = float(depth_img_raw[v, u])
                    if Z > 0 and np.isfinite(Z):
                        Xc = (u - cx) * Z / fx
                        Yc = (v - cy) * Z / fy
                        camera_3d = [round(Xc, 6), round(Yc, 6), round(Z, 6)]

            detections_list.append({
                "target_num": i + 1,
                "label": names[cls_id],
                "confidence": round(conf, 6),
                "bbox": [x1, y1, x2, y2],
                "center_pixel": [cx_px, cy_px],
                "camera_3d": camera_3d,
                "grasp_pose": None,   # 由 auto_stack 填充 baselink 系
            })

            loc = f"  3D=({camera_3d[0]:.3f},{camera_3d[1]:.3f},{camera_3d[2]:.3f})" if camera_3d else ""
            print(f"[YOLO]  目标{i+1}: {names[cls_id]} {conf:.2%}{loc}")

    output_data = {"detections": detections_list}
    if detections_list:
        detections_list.sort(key=lambda d: d["confidence"], reverse=True)
        output_data["best_target"] = detections_list[0]

    with open(RESULTS_PATH, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"[YOLO] 检测到 {len(detections_list)} 个目标 → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
