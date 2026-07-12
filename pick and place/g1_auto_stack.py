#!/usr/bin/env python3
"""
G1 自动叠放流水线（自适应循环）
================================
自动识别堆叠层数，按对应轮次的逻辑执行抓取-放置，直到四层堆叠后停止。

每轮流程:
  关节回位→拍照→YOLO→分析堆叠层数→执行对应层数的抓取放置→下一轮

轮次逻辑（与 g1_pipeline_full.py 一致）:
  第 1 轮 (stack=0/1): 地面放置 — 抓取置信度最高罐子，放在附近空位
  第 2 轮 (stack=2):   2 层堆叠 — 抓取外部罐，放到 2 层堆叠顶部
  第 3 轮 (stack=3):   3 层堆叠 — 抓取外部罐，放到 3 层顶部（Z 校准）
  第 4 轮 (stack=4):   终止 — 四层堆叠完成

用法:
    python3 /userdata/g1_auto_stack.py
"""

import itertools
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
PYTHON = "/home/galbot/miniconda3/envs/yolo/bin/python3"
YOLO_INFER_SCRIPT = "/userdata/g1_yolo_infer_only.py"

RGB_CAPTURE_PATH = "/userdata/rgb_capture.jpg"
DEPTH_NPY_PATH = "/userdata/depth_raw.npy"
RGBD_META_PATH = "/userdata/rgbd_meta.json"
RESULTS_JSON = "/userdata/detection_results.json"

STACK_THRESHOLD = 0.05        # XY 聚类阈值(m) — 低于此值视为堆叠在一起
FOUR_LAYER_THRESHOLD = 0.015  # 四层判定阈值(m) — 全部 ≤ 此值则停止
EXCLUDE_DIST = 0.05           # 排除已抓取位置的距离阈值(m)（第 1 轮用）
CAN_HEIGHT = 0.094            # 单层罐高(m)
LIFT_HEIGHT = 0.40            # 抓取后抬升(m)
APPROACH_OFFSET = 0.10        # 放置预置位上方偏移(m)
GRASP_OFFSET = (-0.15, 0.0, 0.02)   # 抓取偏移 (baselink 系)
GRASP_QUAT = (0.0, 0.0, 0.0, 1.0)   # 末端固定姿态

ROUND_DELAY = 2.0

CAMERA_OPTICAL_FRAME = "left_arm_camera_color_optical_frame"
BASE_LINK_FRAME = "base_link"


# ===================================================================
# 图像解码
# ===================================================================
def decode_compressed_image(compressed_image):
    image_data = compressed_image["data"]
    if compressed_image["format"] == "rgb8":
        return decode_rgb_image(image_data)
    elif compressed_image["format"] == "16UC1":
        return decode_depth_image(compressed_image)
    raise ValueError(f"Unsupported format: {compressed_image['format']}")


def decode_rgb_image(image_data):
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode RGB image")
    return img


def decode_depth_image(image_data):
    depth_img = np.frombuffer(image_data["data"], dtype=np.uint16).copy()
    h, w = image_data["height"], image_data["width"]
    if h == 0 or w == 0:
        raise ValueError(f"Invalid depth dimensions: {h}x{w}")
    depth_img = depth_img.reshape((h, w)).astype(np.float32)
    depth_img /= image_data["depth_scale"]
    return depth_img


# ===================================================================
# 坐标变换
# ===================================================================
def quaternion_to_rotation_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])


def transform_camera_to_baselink(robot, point_cam):
    """相机系 → baselink 变换"""
    transform_data = robot.get_transform(BASE_LINK_FRAME, CAMERA_OPTICAL_FRAME)
    if not transform_data or len(transform_data) < 1:
        return None
    base_to_cam = transform_data[0]  # [x,y,z,qx,qy,qz,qw]
    t_mat = np.eye(4)
    t_mat[:3, :3] = quaternion_to_rotation_matrix(base_to_cam[3:])
    t_mat[:3, 3] = np.array(base_to_cam[:3])
    pt_h = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0])
    pt_base = t_mat @ pt_h
    return (float(pt_base[0]), float(pt_base[1]), float(pt_base[2]))


# ===================================================================
# 距离 + 聚类
# ===================================================================
def dist_xy(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def dist_3d(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2 + (a[2] - b[2])**2)


def cluster_detections(valid):
    """XY 距离聚类，返回按大小降序的簇列表"""
    n = len(valid)
    if n == 0:
        return []
    adj = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            pi = valid[i]["grasp_pose"]
            pj = valid[j]["grasp_pose"]
            if dist_xy(pi[:3], pj[:3]) <= STACK_THRESHOLD:
                adj[i].add(j)
                adj[j].add(i)
    visited = set()
    clusters = []
    for i in range(n):
        if i in visited:
            continue
        component = []
        stack = [i]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            stack.extend(adj[node] - visited)
        clusters.append([valid[idx] for idx in component])
    clusters.sort(key=lambda c: len(c), reverse=True)
    return clusters


def check_four_layer(valid):
    """四层堆叠检测：最高置信度 4 个目标两两 XY ≤ 阈值"""
    if len(valid) < 4:
        return False
    top4 = sorted(valid, key=lambda d: d["confidence"], reverse=True)[:4]
    for i in range(4):
        for j in range(i + 1, 4):
            if dist_xy(top4[i]["grasp_pose"][:3],
                       top4[j]["grasp_pose"][:3]) > FOUR_LAYER_THRESHOLD:
                return False
    print(f"\n  ✅ 四层堆叠确认:")
    for d in top4:
        p = d["grasp_pose"]
        print(f"     目标{d['target_num']}: Z={p[2]:.4f}m conf={d['confidence']:.2%}")
    return True


# ===================================================================
# 图像采集 + YOLO 推理
# ===================================================================
def capture_rgbd(robot, gm):
    """采集 RGB/D + 内参，保存到文件；返回 (rgb_img, depth_raw, K)"""
    rgb_data = robot.get_rgb_data(gm.SensorType.LEFT_ARM_CAMERA)
    if not rgb_data:
        print("  [ERROR] 获取 RGB 失败")
        return None, None, None
    rgb_img = decode_compressed_image(rgb_data)
    cv2.imwrite(RGB_CAPTURE_PATH, rgb_img)
    print(f"  RGB: {rgb_img.shape[1]}x{rgb_img.shape[0]}")

    depth_data = robot.get_depth_data(gm.SensorType.LEFT_ARM_DEPTH_CAMERA)
    camera_info = robot.get_camera_intrinsic(gm.SensorType.LEFT_ARM_DEPTH_CAMERA)
    if not camera_info:
        print("  [ERROR] 获取内参失败")
        return None, None, None
    K = camera_info["K"]
    print(f"  内参: fx={K[0]:.4f} fy={K[4]:.4f} cx={K[2]:.4f} cy={K[5]:.4f}")

    depth_raw = None
    if depth_data and "data" in depth_data:
        depth_raw = decode_compressed_image(depth_data)
        np.save(DEPTH_NPY_PATH, depth_raw)
        print(f"  Depth: {depth_raw.shape[1]}x{depth_raw.shape[0]}")

    meta = {"K": K}
    with open(RGBD_META_PATH, "w") as f:
        json.dump(meta, f)

    return rgb_img, depth_raw, K


def run_yolo_inference():
    """运行 YOLO 推理子进程（不接触 robot）"""
    result = subprocess.run([PYTHON, YOLO_INFER_SCRIPT],
                            capture_output=False, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] YOLO 退出码 {result.returncode}")
        return False
    return True


def load_yolo_results(robot):
    """读取 YOLO 结果，将 camera_3d 转换为 baselink grasp_pose"""
    if not os.path.exists(RESULTS_JSON):
        print(f"  [ERROR] 无检测结果文件")
        return []

    with open(RESULTS_JSON, "r") as f:
        data = json.load(f)

    raw = data.get("detections", [])
    valid = []
    for d in raw:
        cam3d = d.get("camera_3d")
        if cam3d is None:
            continue
        pt_base = transform_camera_to_baselink(robot, cam3d)
        if pt_base is None:
            continue
        d["grasp_pose"] = [
            round(pt_base[0] + GRASP_OFFSET[0], 6),
            round(pt_base[1] + GRASP_OFFSET[1], 6),
            round(pt_base[2] + GRASP_OFFSET[2], 6),
            GRASP_QUAT[0], GRASP_QUAT[1],
            GRASP_QUAT[2], GRASP_QUAT[3],
        ]
        valid.append(d)
    return valid


# ===================================================================
# 运动执行辅助
# ===================================================================
def print_status(status, gm):
    if status == gm.MotionStatus.SUCCESS:
        return "SUCCESS"
    elif status == gm.MotionStatus.TIMEOUT:
        return "TIMEOUT"
    elif status == gm.MotionStatus.FAULT:
        return "FAULT"
    elif status == gm.MotionStatus.INVALID_INPUT:
        return "INVALID_INPUT"
    elif status == gm.MotionStatus.IN_PROGRESS:
        return "IN_PROGRESS"
    elif status == gm.MotionStatus.STOPPED_UNREACHED:
        return "STOPPED_UNREACHED"
    else:
        return str(status)


def move_to_pose(motion, gm, pose, label, timeout_s=10.0, retry=2):
    """封装 set_end_effector_pose 调用（带重试）"""
    last_status = None
    for attempt in range(1 + retry):
        try:
            s = motion.set_end_effector_pose(
                target_pose=pose,
                end_effector_frame="left_arm",
                reference_frame="base_link",
                enable_collision_check=False,
                is_blocking=True, timeout=timeout_s,
                params=gm.Parameter())
            last_status = s
            if s == gm.MotionStatus.SUCCESS:
                if attempt > 0:
                    print(f"    {label} (重试#{attempt}): {print_status(s, gm)}")
                else:
                    print(f"    {label}: {print_status(s, gm)}")
                return s
            else:
                print(f"    {label} (尝试#{attempt + 1}): {print_status(s, gm)}{'  🔄 重试...' if attempt < retry else ''}")
                if attempt < retry:
                    time.sleep(1.0)
        except Exception as e:
            print(f"    {label}: ❌ {e}")
            last_status = None
            if attempt < retry:
                time.sleep(1.0)
    return last_status


def get_current_pose(motion, gm, label=""):
    """获取当前末端 pose"""
    try:
        s, pose = motion.get_end_effector_pose(
            end_effector_frame="left_arm_end_effector_mount_link",
            reference_frame="base_link")
        if s != gm.MotionStatus.SUCCESS or not pose or len(pose) < 7:
            print(f"  ❌ 获取末端 pose 失败: {print_status(s, gm)}")
            return None
        return list(pose)
    except Exception as e:
        print(f"  ❌ 获取末端 pose 异常: {e}")
        return None


# ===================================================================
# 主流程
# ===================================================================
def main():
    print("=" * 70)
    print("  G1 自动叠放流水线")
    print("  循环: 关节回位→拍照→YOLO→分析→抓取→放置→重复")
    print(f"  终止: 检测到四层堆叠 (XY ≤ {FOUR_LAYER_THRESHOLD}m)")
    print("=" * 70)

    # ---------------------------------------------------------------
    # 初始化 SDK（整个生命周期只一次）
    # ---------------------------------------------------------------
    try:
        import galbot_sdk.g1 as gm
        from galbot_sdk.g1 import (ControlStatus, GalbotMotion,
                                   GalbotRobot, G1JointGroup, SensorType)
    except ImportError:
        print("[ERROR] 导入 galbot_sdk 失败")
        sys.exit(1)

    motion = GalbotMotion()
    robot = GalbotRobot()

    if not motion.init():
        print("[ERROR] GalbotMotion 初始化失败"); sys.exit(1)
    print("GalbotMotion 初始化成功")

    sensor_set = {SensorType.LEFT_ARM_CAMERA, SensorType.LEFT_ARM_DEPTH_CAMERA}
    if not robot.init(sensor_set):
        print("[ERROR] GalbotRobot 初始化失败"); sys.exit(1)
    print("GalbotRobot 初始化成功（摄像头常开）")
    time.sleep(1)

    timeout_s = 30.0
    round_num = 0
    exit_reason = "未知"

    while True:
        round_num += 1
        print(f"\n{'#' * 70}")
        print(f"# 第 {round_num} 轮 {'#' * (55 - len(str(round_num)))}")
        print(f"{'#' * 70}")

        # ===========================================================
        # A. 关节回位 + 张开夹爪
        # ===========================================================
        print(f"\n  ── [A] 关节回位 ──")
        robot.set_gripper_command(G1JointGroup.left_gripper, 0.095, 0.05, 10, True)

        joint_pos = [1.97061288356781, -1.5126245021820068,
                     -0.8998690843582153, -1.8551348447799683,
                     -0.36321696639060974, -0.6928311586380005,
                     0.35904738306999207]
        status = robot.set_joint_positions(
            joint_pos, ["left_arm"], [], True, 0.1, 20)
        print(f"  {'✅ 关节回位 + 夹爪张开' if status == ControlStatus.SUCCESS else f'⚠️  {status}'}")

        time.sleep(3)  # 等待相机稳定

        # ===========================================================
        # B. 采集图像 + YOLO 推理
        # ===========================================================
        print(f"\n  ── [B] 采集图像 ──")
        rgb_img, depth_raw, K = capture_rgbd(robot, gm)
        if rgb_img is None:
            exit_reason = "采集图像失败"
            break

        print(f"\n  ── [C] YOLO 推理 ──")
        if not run_yolo_inference():
            exit_reason = "YOLO 推理失败"
            break

        # ===========================================================
        # D. 加载结果 → baselink grasp_pose
        # ===========================================================
        print(f"\n  ── [D] 解析检测结果 ──")
        valid = load_yolo_results(robot)

        if not valid:
            print("  [WARN] 无有效 3D 目标")
            exit_reason = "无有效目标"
            break

        print(f"  有效目标: {len(valid)} 个")
        for d in valid:
            p = d["grasp_pose"]
            print(f"    目标{d['target_num']}: conf={d['confidence']:.2%}"
                  f"  ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})")

        if len(valid) < 2:
            print("  [WARN] 不足 2 个目标")
            exit_reason = "目标不足"
            break

        # ===========================================================
        # E. 检查终止条件：四层堆叠
        # ===========================================================
        if check_four_layer(valid):
            print(f"\n  ✅ 四层堆叠完成！共 {round_num - 1} 次叠放")
            exit_reason = "四层堆叠完成"
            break

        # ===========================================================
        # F. 聚类 → 确定堆叠层数
        # ===========================================================
        clusters = cluster_detections(valid)
        stack_cluster = clusters[0] if clusters else []
        stack_size = len(stack_cluster)

        print(f"\n  ── [F] 堆叠分析: {stack_size} 层 ──")
        for i, cl in enumerate(clusters):
            ids = [d["target_num"] for d in cl]
            print(f"    簇{i+1}: 目标{ids}")

        # ===========================================================
        # G. 按堆叠层数确定抓取 + 放置目标
        # ===========================================================
        if stack_size <= 1:
            # --------------------------------------------------------
            # 轮次 1: 地面放置（与 g1_place_after_grasp.py 一致）
            # --------------------------------------------------------
            print(f"\n  ── [G] 模式: 地面放置 ──")

            # 抓取目标：置信度最高
            valid_sorted = sorted(valid, key=lambda d: d["confidence"], reverse=True)
            grasp_target = valid_sorted[0]
            grasp_pose = grasp_target["grasp_pose"]
            print(f"  抓取: 目标{grasp_target['target_num']} (conf={grasp_target['confidence']:.2%})")
            print(f"  pose: {grasp_pose}")

            # 放置目标：等抓取后再决定（需要 pre_lift_pose）
            # 先执行抓取
            print(f"\n  ── 运动：抓取 ──")
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.095, 0.05, 10, True)

            s = move_to_pose(motion, gm, grasp_pose, "前往抓取点", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "抓取运动失败"
                break

            time.sleep(1)
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.064, 0.05, 10, True)
            print("  ✅ 已抓取")

            # 获取当前 pose（抓取后的位置 = pre_lift_pose）
            cur_pose = get_current_pose(motion, gm)
            if cur_pose is None:
                exit_reason = "获取末端 pose 失败"
                break
            pre_lift_pose = list(cur_pose)
            print(f"  抓取末端 pose: {pre_lift_pose}")

            # 抬升
            lift_pose = list(pre_lift_pose)
            lift_pose[2] = pre_lift_pose[2] + LIFT_HEIGHT
            s = move_to_pose(motion, gm, lift_pose, f"抬升 {LIFT_HEIGHT}m", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "抬升运动失败"
                break
            print("  ✅ 抬升成功")

            # 找放置目标：排除 pre_lift_pose 附近 (< EXCLUDE_DIST)
            print(f"\n  ── 选择放置目标 ──")
            closest_target = None
            closest_dist = float("inf")
            excluded = 0
            for d in [x for x in valid if x["target_num"] != grasp_target["target_num"]]:
                p = d["grasp_pose"]
                dd = dist_3d(pre_lift_pose[:3], p[:3])
                if dd < EXCLUDE_DIST:
                    print(f"    目标{d['target_num']} — 距离 {dd:.4f}m [排除=抓取原点]")
                    excluded += 1
                    continue
                print(f"    目标{d['target_num']} — 距离 {dd:.4f}m")
                if dd < closest_dist:
                    closest_dist = dd
                    closest_target = d

            if not closest_target:
                print("  [ERROR] 所有目标均被排除")
                exit_reason = "无可用放置目标"
                break

            place_pose = list(closest_target["grasp_pose"])
            print(f"  放置: 目标{closest_target['target_num']} (距离 {closest_dist:.4f}m)")
            print(f"  pose: {place_pose}")

            # 前往预置位 → 下降 → 释放
            place_up = list(place_pose)
            place_up[2] = place_pose[2] + APPROACH_OFFSET

            s = move_to_pose(motion, gm, place_up, "前往预置位", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "前往预置位失败"
                break

            time.sleep(1)

            s = move_to_pose(motion, gm, place_pose, "下降到放置位", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "下降到放置位失败"
                break

            time.sleep(1)
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.11, 0.05, 10, True)
            print("  ✅ 物体已释放")

        elif stack_size == 2:
            # --------------------------------------------------------
            # 轮次 2: 2 层堆叠（与 g1_round2_stacked.py 一致）
            # --------------------------------------------------------
            print(f"\n  ── [G] 模式: 2 层堆叠 ──")

            # 堆叠簇 = XY 最紧凑的 2 个目标
            # 使用 BFS 聚类结果：size=2 的簇已经是最近对
            stack_sorted = sorted(stack_cluster, key=lambda d: d["grasp_pose"][2])
            stack_bottom, stack_top = stack_sorted[0], stack_sorted[1]
            place_pose = list(stack_top["grasp_pose"])  # 上层 = 放置位，无 Z 校准

            # 抓取目标：排除堆叠簇，剩余中置信度最高
            stack_ids = {d["target_num"] for d in stack_cluster}
            remaining = sorted(
                [d for d in valid if d["target_num"] not in stack_ids],
                key=lambda d: d["confidence"], reverse=True)
            if not remaining:
                print("  [ERROR] 无可抓取目标")
                exit_reason = "无可抓取目标"
                break
            grasp_target = remaining[0]
            grasp_pose = grasp_target["grasp_pose"]

            print(f"  堆叠下层: 目标{stack_bottom['target_num']} (Z={stack_bottom['grasp_pose'][2]:.4f}m)")
            print(f"  堆叠上层: 目标{stack_top['target_num']} (Z={stack_top['grasp_pose'][2]:.4f}m)")
            print(f"  放置位 (上层, 无校准): {place_pose}")
            print(f"  抓取: 目标{grasp_target['target_num']} (conf={grasp_target['confidence']:.2%})")
            print(f"  pose: {grasp_pose}")

            # 执行抓取 → 抬升 → 放置
            print(f"\n  ── 运动：抓取 ──")
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.095, 0.05, 10, True)

            s = move_to_pose(motion, gm, grasp_pose, "前往抓取点", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "抓取运动失败 (stack=2)"
                break

            time.sleep(1)
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.064, 0.05, 10, True)
            print("  ✅ 已抓取")

            cur_pose = get_current_pose(motion, gm)
            if cur_pose is None:
                exit_reason = "获取末端 pose 失败 (stack=2)"
                break
            lift_pose = list(cur_pose)
            lift_pose[2] = cur_pose[2] + LIFT_HEIGHT
            s = move_to_pose(motion, gm, lift_pose, f"抬升 {LIFT_HEIGHT}m", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "抬升失败 (stack=2)"
                break

            print(f"\n  ── 运动：放置 ──")
            place_up = list(place_pose)
            place_up[2] = place_pose[2] + APPROACH_OFFSET

            s = move_to_pose(motion, gm, place_up, "前往预置位", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "前往预置位失败 (stack=2)"
                break

            time.sleep(1)

            s = move_to_pose(motion, gm, place_pose, "下降到放置位", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "放置失败 (stack=2)"
                break

            time.sleep(1)
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.11, 0.05, 10, True)
            print("  ✅ 物体已释放")

        elif stack_size == 3:
            # --------------------------------------------------------
            # 轮次 3: 3 层堆叠（与 g1_round3_stacked.py 一致）
            # --------------------------------------------------------
            print(f"\n  ── [G] 模式: 3 层堆叠 (Z 校准) ──")

            # 堆叠簇 = XY 最紧凑的 3 个目标
            stack_sorted = sorted(stack_cluster, key=lambda d: d["grasp_pose"][2])
            stack_1, stack_2, stack_3 = stack_sorted  # 底层、中层、上层

            # Z 校准
            z_base = stack_1["grasp_pose"][2]
            z_top_calib = z_base + 2 * CAN_HEIGHT  # base + 2*0.094
            place_pose = list(stack_3["grasp_pose"])
            place_pose[2] = z_top_calib

            # 抓取目标：排除堆叠簇，剩余中置信度最高
            stack_ids = {d["target_num"] for d in stack_cluster}
            remaining = sorted(
                [d for d in valid if d["target_num"] not in stack_ids],
                key=lambda d: d["confidence"], reverse=True)
            if not remaining:
                print("  [ERROR] 无可抓取目标")
                exit_reason = "无可抓取目标"
                break
            grasp_target = remaining[0]
            grasp_pose = grasp_target["grasp_pose"]

            print(f"  底层: 目标{stack_1['target_num']} (检测 Z={stack_1['grasp_pose'][2]:.4f}m)")
            print(f"  中层: 目标{stack_2['target_num']} (检测 Z={stack_2['grasp_pose'][2]:.4f}m)")
            print(f"  上层: 目标{stack_3['target_num']} (检测 Z={stack_3['grasp_pose'][2]:.4f}m)")
            print(f"  校准上层 Z: {z_top_calib:.4f}m (= {z_base:.4f} + 2×{CAN_HEIGHT})")
            print(f"  放置位 (校准后): {place_pose}")
            print(f"  抓取: 目标{grasp_target['target_num']} (conf={grasp_target['confidence']:.2%})")
            print(f"  pose: {grasp_pose}")

            # 执行抓取 → 抬升 → 放置
            print(f"\n  ── 运动：抓取 ──")
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.095, 0.05, 10, True)

            s = move_to_pose(motion, gm, grasp_pose, "前往抓取点", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "抓取运动失败 (stack=3)"
                break

            time.sleep(1)
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.064, 0.05, 10, True)
            print("  ✅ 已抓取")

            cur_pose = get_current_pose(motion, gm)
            if cur_pose is None:
                exit_reason = "获取末端 pose 失败 (stack=3)"
                break
            lift_pose = list(cur_pose)
            lift_pose[2] = cur_pose[2] + LIFT_HEIGHT
            s = move_to_pose(motion, gm, lift_pose, f"抬升 {LIFT_HEIGHT}m", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "抬升失败 (stack=3)"
                break

            print(f"\n  ── 运动：放置 ──")
            place_up = list(place_pose)
            place_up[2] = place_pose[2] + APPROACH_OFFSET

            s = move_to_pose(motion, gm, place_up, "前往预置位", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "前往预置位失败 (stack=3)"
                break

            time.sleep(1)

            s = move_to_pose(motion, gm, place_pose, "下降到放置位", timeout_s)
            if s is None or s != gm.MotionStatus.SUCCESS:
                exit_reason = "放置失败 (stack=3)"
                break

            time.sleep(1)
            robot.set_gripper_command(G1JointGroup.left_gripper, 0.11, 0.05, 10, True)
            print("  ✅ 物体已释放")

        else:
            # --------------------------------------------------------
            # 未知堆叠层数
            # --------------------------------------------------------
            print(f"  [WARN] 未知堆叠层数: {stack_size}，跳过本轮")
            exit_reason = f"未知堆叠层数 {stack_size}"
            break

        print(f"\n  ── [R{round_num}] 完成 ──")
        time.sleep(ROUND_DELAY)

    # =================================================================
    # 清理
    # =================================================================
    print(f"\n{'=' * 70}")
    print("  清理机器人资源...")
    robot.request_shutdown()
    robot.wait_for_shutdown()
    robot.destroy()
    print("  资源已释放")

    print(f"\n{'=' * 70}")
    print("  G1 自动叠放流水线结束")
    print(f"{'=' * 70}")
    print(f"  总轮数: {round_num}")
    print(f"  终止原因: {exit_reason}\n")


if __name__ == "__main__":
    main()
