"""
G1 机器人左臂摄像头检测示例 + 三维坐标计算
============================================
1. 初始化机器人，开启左臂 RGB + 深度摄像头
2. 采集 RGB 图像和深度图像，获取相机内参
3. 使用 YOLO 模型（/userdata/yo/best.pt）检测目标（置信度阈值 0.75）
4. 在 RGB 图像上绘制检测结果并保存
5. 对每个检测目标：
   a) 计算检测框中心像素坐标 (u, v)
   b) 读取深度图中对应位置的深度值 Z（米）
   c) 利用相机内参计算相机坐标系下的 (X, Y, Z)
   d) 通过 robot.get_transform() 获取相机到 baselink 的变换
   e) 将三维点变换到机器人 baselink 坐标系并打印
6. 保存深度图（伪彩色可视化）

用法:
    /home/galbot/miniconda3/envs/yolo/bin/python3 /userdata/g1_left_arm_yolo_detection.py
"""

import json
import os
import sys
import time
from typing import Optional, List, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 1. 导入 robot SDK
# ---------------------------------------------------------------------------
try:
    from galbot_sdk.g1 import GalbotRobot, SensorType
except ImportError:
    print("import galbot_sdk failed, please install it first or check PYTHONPATH")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 2. 导入 YOLO
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO
except ImportError:
    print("import ultralytics failed, activate conda env 'yolo' first")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
YOLO_WEIGHTS = "/userdata/yo/best.pt"
CONF_THRESHOLD = 0.75
SAVE_DIR = "/userdata"
RGB_SAVE_PATH = os.path.join(SAVE_DIR, "rgb_detection_result.jpg")
DEPTH_SAVE_PATH = os.path.join(SAVE_DIR, "depth_visualization.jpg")
RESULTS_JSON_PATH = os.path.join(SAVE_DIR, "detection_results.json")

# 相机坐标系 -> baselink 的 TF  frame 名称
CAMERA_OPTICAL_FRAME = "left_arm_camera_color_optical_frame"
BASE_LINK_FRAME = "base_link"


# ---------------------------------------------------------------------------
# 图像解码
# ---------------------------------------------------------------------------
def decode_compressed_image(compressed_image):
    """解码压缩图像数据"""
    image_data = compressed_image["data"]
    if compressed_image["format"] == "rgb8":
        return decode_rgb_image(image_data)
    elif compressed_image["format"] == "16UC1":
        return decode_depth_image(compressed_image)
    else:
        raise ValueError(f"Unsupported data format: {compressed_image['format']}")


def decode_rgb_image(image_data):
    """解码 RGB 图像数据 -> BGR OpenCV 图像"""
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode RGB image")
    return img


def decode_depth_image(image_data):
    """解码深度图像数据 -> 以米为单位的 float32 矩阵"""
    depth_img = np.frombuffer(image_data["data"], dtype=np.uint16).copy()
    if "height" not in image_data or "width" not in image_data:
        raise ValueError("Missing 'height' or 'width' in depth image metadata.")
    h, w = image_data["height"], image_data["width"]
    if h == 0 or w == 0:
        raise ValueError(f"Invalid depth dimensions: {h}x{w}")
    depth_img = depth_img.reshape((h, w)).astype(np.float32)
    depth_img /= image_data["depth_scale"]  # 转换为米
    return depth_img


# ---------------------------------------------------------------------------
# 四元数 -> 旋转矩阵（手动实现，避免依赖 scipy）
# ---------------------------------------------------------------------------
def quaternion_to_rotation_matrix(q):
    """
    将四元数 [qx, qy, qz, qw] 转换为 3x3 旋转矩阵。
    """
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# ---------------------------------------------------------------------------
# 绘制检测结果
# ---------------------------------------------------------------------------
COLORS = [
    (56, 56, 255),   # 红牛罐红色
]


def draw_detections(image: np.ndarray, results) -> np.ndarray:
    """在图像上绘制 YOLO 检测框、类别和置信度。"""
    annotated = image.copy()

    if results[0].boxes is None:
        return annotated

    boxes = results[0].boxes.xyxy.cpu().numpy()       # (N, 4)
    confs = results[0].boxes.conf.cpu().numpy()        # (N,)
    clses = results[0].boxes.cls.cpu().numpy().astype(int)  # (N,)
    names = results[0].names                           # {0: 'redbull_can'}

    for i in range(len(boxes)):
        x1, y1, x2, y2 = map(int, boxes[i])
        conf = confs[i]
        cls_id = clses[i]
        target_num = i + 1
        color = COLORS[cls_id % len(COLORS)]

        # 标签第 1 行: "目标N"（大号粗体）
        label_main = f"目标{target_num}"
        (tw_m, th_m), _ = cv2.getTextSize(label_main, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        # 标签第 2 行: "redbull_can 0.98"（小号，放在主标签下方）
        label_sub = f"{names[cls_id]} {conf:.2f}"
        (tw_s, th_s), _ = cv2.getTextSize(label_sub, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

        # 主标签背景（上方）
        label_w = max(tw_m, tw_s) + 12
        cv2.rectangle(annotated, (x1, y1 - th_m - th_s - 16), (x1 + label_w, y1), color, -1)
        cv2.putText(annotated, label_main, (x1 + 6, y1 - th_s - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(annotated, label_sub, (x1 + 6, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # 在框中心画一个十字标记
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        cv2.drawMarker(annotated, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 10, 2)

    return annotated


# ---------------------------------------------------------------------------
# 核心：像素 + 深度 -> 相机坐标系三维点
# ---------------------------------------------------------------------------
def compute_3d_camera(u: int, v: int, depth: np.ndarray, fx: float, fy: float,
                      cx: float, cy: float) -> Optional[Tuple[float, float, float]]:
    """
    根据像素坐标 (u, v) 和深度图，计算出该点在相机坐标系下的三维坐标。

    参考 example4_sensor_data_collect.py 中的 depth_rgb_to_pointcloud():
        Z = depth[v, u]                # 深度值（米）
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy

    Parameters:
        u, v: 像素坐标（列, 行）
        depth: (H, W) 深度图，单位米
        fx, fy, cx, cy: 相机内参

    Returns:
        (X, Y, Z) 相机坐标系下三维坐标（米），若深度无效（<=0 或越界）返回 None
    """
    H, W = depth.shape
    if u < 0 or u >= W or v < 0 or v >= H:
        return None

    Z = float(depth[v, u])
    if Z <= 0 or not np.isfinite(Z):
        return None

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return (X, Y, Z)


def transform_to_baselink(robot: GalbotRobot, point_cam: Tuple[float, float, float]
                          ) -> Optional[Tuple[float, float, float]]:
    """
    将相机坐标系下的三维点变换到 baselink 坐标系。

    参考 example5_pick_and_place.py 中的 pose_camera_to_base():
        - robot.get_transform(target_frame, source_frame) 返回 [x,y,z, qx,qy,qz,qw]
        - 构造 4x4 齐次变换矩阵，左乘相机坐标系下的点

    Parameters:
        robot: GalbotRobot 实例
        point_cam: (X, Y, Z) 相机坐标系下坐标（米）

    Returns:
        (X, Y, Z) baselink 坐标系下坐标（米），失败返回 None
    """
    # 获取相机到 baselink 的变换
    transform_data = robot.get_transform(BASE_LINK_FRAME, CAMERA_OPTICAL_FRAME)
    if transform_data is None or len(transform_data) < 1:
        print("        [WARN] get_transform returned None")
        return None

    base_to_cam = transform_data[0]  # [x, y, z, qx, qy, qz, qw]

    # 构造 4x4 变换矩阵
    t_mat = np.eye(4)
    t_mat[:3, :3] = quaternion_to_rotation_matrix(base_to_cam[3:])
    t_mat[:3, 3] = np.array(base_to_cam[:3])

    # 齐次坐标变换
    pt_cam_h = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0])
    pt_base_h = t_mat @ pt_cam_h

    return (float(pt_base_h[0]), float(pt_base_h[1]), float(pt_base_h[2]))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("G1 左臂摄像头 YOLO 检测 + 三维坐标计算")
    print("=" * 60)

    # ---------- 加载 YOLO 模型 ----------
    print(f"\n[1/6] 加载 YOLO 模型: {YOLO_WEIGHTS}")
    model = YOLO(YOLO_WEIGHTS)
    print(f"     类别: {model.names}")

    # ---------- 初始化机器人 ----------
    print("\n[2/6] 初始化机器人，开启左臂摄像头...")
    robot = GalbotRobot()
    enable_sensor_set = {
        SensorType.LEFT_ARM_CAMERA,          # RGB
        SensorType.LEFT_ARM_DEPTH_CAMERA,    # Depth
    }
    robot.init(enable_sensor_set)
    print("     机器人初始化成功")

    # 等待传感器数据稳定
    print("\n[3/6] 等待传感器数据 (5s)...")
    time.sleep(5)

    # ---------- 获取 RGB 图像 ----------
    print("\n[4/6] 采集 RGB + 深度图像...")
    rgb_data = robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA)
    if not rgb_data:
        print("     [ERROR] 未获取到 RGB 图像数据")
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        return

    rgb_img = decode_compressed_image(rgb_data)
    print(f"     RGB 图像尺寸: {rgb_img.shape[1]}x{rgb_img.shape[0]}")

    # ---------- 获取深度图像 ----------
    depth_img_raw: Optional[np.ndarray] = None
    depth_data = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
    if depth_data and "data" in depth_data:
        depth_img_raw = decode_compressed_image(depth_data)
        print(f"     深度图像尺寸: {depth_img_raw.shape[1]}x{depth_img_raw.shape[0]}")
        print(f"     深度范围: {depth_img_raw.min():.3f}m ~ {depth_img_raw.max():.3f}m")
    else:
        print("     [WARN] 未获取到深度图像数据")

    # ---------- 获取相机内参 ----------
    print("\n[5/6] 获取相机内参...")
    camera_info = robot.get_camera_intrinsic(SensorType.LEFT_ARM_DEPTH_CAMERA)
    if camera_info is None:
        print("     [ERROR] 未获取到相机内参！")
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        return

    K = camera_info["K"]
    fx, fy = K[0], K[4]
    cx, cy = K[2], K[5]
    print(f"     内参: fx={fx:.4f}, fy={fy:.4f}, cx={cx:.4f}, cy={cy:.4f}")
    print(f"     图像尺寸: {camera_info['width']}x{camera_info['height']}")

    # ---------- YOLO 推理 ----------
    print(f"\n[6/6] YOLO 推理 (conf ≥ {CONF_THRESHOLD})...")
    results = model(rgb_img, conf=CONF_THRESHOLD)

    dets = results[0].boxes
    detections_list = []  # 导出给外部使用

    if dets is None or len(dets) == 0:
        print("     未检测到目标")
    else:
        print(f"     检测到 {len(dets)} 个目标:\n")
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
            label = names[cls_id]
            target_num = i + 1

            print(f"   ═══ 目标 {target_num}: {label} (置信度: {conf:.2%}) ═══")
            print(f"       检测框: [{x1}, {y1}, {x2}, {y2}]")
            print(f"       中心像素: (u={cx_px}, v={cy_px})")

            # 当前目标的导出字典
            det_entry = {
                "target_num": target_num,
                "label": label,
                "confidence": round(conf, 6),
                "bbox": [x1, y1, x2, y2],
                "center_pixel": [cx_px, cy_px],
                "grasp_pose": None,  # baselink 下 [x,y,z,qx,qy,qz,qw]
            }

            # ---- 计算相机坐标系下坐标 ----
            if depth_img_raw is not None:
                pt_cam = compute_3d_camera(cx_px, cy_px, depth_img_raw,
                                           fx, fy, cx, cy)
                if pt_cam is not None:
                    print(f"       相机坐标系: X={pt_cam[0]:.4f}m, Y={pt_cam[1]:.4f}m, Z={pt_cam[2]:.4f}m")

                    # ---- 变换到 baselink 坐标系 ----
                    pt_base = transform_to_baselink(robot, pt_cam)
                    if pt_base is not None:
                        print(f"       检测中心 baselink: X={pt_base[0]:.4f}m, Y={pt_base[1]:.4f}m, Z={pt_base[2]:.4f}m")

                        # ---- 加上 offset 得到抓取点，固定末端姿态 ----
                        GRASP_OFFSET = (-0.14, 0.0, 0.02)   # (x, y, z) 偏移
                        GRASP_QUAT = (0.0, 0.0, 0.0, 1.0)   # 固定姿态（无旋转）

                        grasp_x = round(pt_base[0] + GRASP_OFFSET[0], 6)
                        grasp_y = round(pt_base[1] + GRASP_OFFSET[1], 6)
                        grasp_z = round(pt_base[2] + GRASP_OFFSET[2], 6)
                        grasp_pose = (grasp_x, grasp_y, grasp_z,
                                      GRASP_QUAT[0], GRASP_QUAT[1],
                                      GRASP_QUAT[2], GRASP_QUAT[3])

                        det_entry["grasp_pose"] = list(grasp_pose)

                        print(f"       ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓")
                        print(f"       ┃  抓取点 baselink: X={grasp_x:.4f}, Y={grasp_y:.4f}, Z={grasp_z:.4f}  ┃")
                        print(f"       ┃  末端姿态:        qx={GRASP_QUAT[0]:.1f}, qy={GRASP_QUAT[1]:.1f}, qz={GRASP_QUAT[2]:.1f}, qw={GRASP_QUAT[3]:.1f}  ┃")
                        print(f"       ┃  完整抓取 Pose:   {list(grasp_pose)}  ┃")
                        print(f"       ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛")
                    else:
                        print("       [WARN] 坐标变换失败")
                else:
                    print(f"       [WARN] 中心像素深度无效或越界")
            else:
                print(f"       [WARN] 无深度数据，跳过三维坐标计算")
            print()

            detections_list.append(det_entry)

    # ---------- 导出检测结果 JSON ----------
    output_data = {
        "detections": detections_list,
    }
    if detections_list:
        # 按置信度降序排列，首位即为最佳目标
        detections_list.sort(key=lambda d: d["confidence"], reverse=True)
        output_data["best_target"] = detections_list[0]

    with open(RESULTS_JSON_PATH, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"    检测结果 JSON 已导出: {RESULTS_JSON_PATH}")
    if detections_list:
        best = output_data["best_target"]
        print(f"    最佳目标: 目标{best['target_num']} (置信度: {best['confidence']:.2%})")
        print(f"    最佳抓取 Pose: {best['grasp_pose']}")

    # ---------- 绘制 + 保存 ----------
    annotated_img = draw_detections(rgb_img, results)

    cv2.imwrite(RGB_SAVE_PATH, annotated_img)
    print(f"    检测结果已保存: {RGB_SAVE_PATH}")

    if depth_img_raw is not None:
        depth_norm = cv2.normalize(depth_img_raw, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = cv2.applyColorMap(depth_norm.astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imwrite(DEPTH_SAVE_PATH, depth_vis)
        print(f"    深度图已保存:    {DEPTH_SAVE_PATH}")

    # ---------- 清理 ----------
    print("\n清理机器人资源...")
    robot.request_shutdown()
    robot.wait_for_shutdown()
    robot.destroy()
    print("完成！")


if __name__ == "__main__":
    main()
