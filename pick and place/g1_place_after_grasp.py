"""
G1 机械臂放置脚本（抓取后执行）
==============================
抓取完成后调用此脚本，流程：
  1. 在已抓取的当前位置上抬升 (0, 0, 0.40)m
  2. 从检测结果中选取距离最近（欧氏距离）的抓取 pose
  3. 在该 pose 基础上加 (0, 0, 0.10) 作为预置位
  4. 稳定 1s
  5. 下降到最终放置位
  6. 停留 1s，张开夹爪释放物体

用法:
    python3 /userdata/g1_place_after_grasp.py
"""

import json
import os
import sys
import time
import math

RESULTS_JSON = "/userdata/detection_results.json"

# ---------------------------------------------------------------------------
# 辅助：欧氏距离 (x, y 平面 + z 加权)
# ---------------------------------------------------------------------------
def dist_3d(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2 + (a[2] - b[2])**2)


# ---------------------------------------------------------------------------
# 1. 加载检测结果
# ---------------------------------------------------------------------------
print("=" * 60)
print("加载检测结果...")
print("=" * 60)

if not os.path.exists(RESULTS_JSON):
    print(f"[ERROR] 未找到: {RESULTS_JSON}")
    sys.exit(1)

with open(RESULTS_JSON, "r") as f:
    data = json.load(f)

detections = data.get("detections", [])
valid = [d for d in detections if d.get("grasp_pose") is not None]
if not valid:
    print("[ERROR] 无有效抓取 pose")
    sys.exit(1)

print(f"有效检测目标: {len(valid)} 个")

# ---------------------------------------------------------------------------
# 2. 初始化机器人 + Motion
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("初始化机器人...")
print("=" * 60)

try:
    import galbot_sdk.g1 as gm
    from galbot_sdk.g1 import GalbotMotion, GalbotRobot, G1JointGroup, ControlStatus
except ImportError:
    print("[ERROR] 导入 galbot_sdk 失败")
    sys.exit(1)


def print_status(status):
    if status == gm.MotionStatus.SUCCESS:
        print("  结果: SUCCESS — 成功")
    elif status == gm.MotionStatus.TIMEOUT:
        print("  结果: TIMEOUT — 超时")
    elif status == gm.MotionStatus.FAULT:
        print("  结果: FAULT — 故障")
    elif status == gm.MotionStatus.INVALID_INPUT:
        print("  结果: INVALID_INPUT — 非法输入")
    elif status == gm.MotionStatus.IN_PROGRESS:
        print("  结果: IN_PROGRESS — 运动中")
    elif status == gm.MotionStatus.STOPPED_UNREACHED:
        print("  结果: STOPPED_UNREACHED — 停止未到达")
    else:
        print(f"  结果: {status}")


motion = GalbotMotion()
robot = GalbotRobot()

if not motion.init():
    print("[ERROR] GalbotMotion 初始化失败")
    sys.exit(1)
print("GalbotMotion 初始化成功")

if not robot.init():
    print("[ERROR] GalbotRobot 初始化失败")
    sys.exit(1)
print("GalbotRobot 初始化成功")

time.sleep(1)

# ---------------------------------------------------------------------------
# 3. 获取当前末端 pose，抬升 (0, 0, 0.40)
# ---------------------------------------------------------------------------
target_chain = "left_arm"
reference_frame = "base_link"
timeout_s = 10.0

print(f"\n{'=' * 60}")
print("获取当前左臂末端 pose...")
print(f"{'=' * 60}")

try:
    status, current_pose = motion.get_end_effector_pose(
        end_effector_frame=f"{target_chain}_end_effector_mount_link",
        reference_frame=reference_frame
    )
    print_status(status)
    if status != gm.MotionStatus.SUCCESS:
        print("[ERROR] 获取末端 pose 失败")
        sys.exit(1)
    print(f"当前末端 pose: {current_pose}")
except Exception as e:
    print(f"[ERROR] 获取末端 pose 异常: {e}")
    sys.exit(1)

# 保存抬升前的原始位置（后续选取最近目标使用）
pre_lift_pose = list(current_pose)

# 抬升 pose: 在当前位置基础上 Z+0.40
lift_pose = list(pre_lift_pose)
lift_pose[2] = pre_lift_pose[2] + 0.40

print(f"抬升目标 (Z+0.40): {lift_pose}")

try:
    status = motion.set_end_effector_pose(
        target_pose=lift_pose,
        end_effector_frame=target_chain,
        reference_frame=reference_frame,
        enable_collision_check=False,
        is_blocking=True,
        timeout=timeout_s,
        params=gm.Parameter(),
    )
    print_status(status)
    if status == gm.MotionStatus.SUCCESS:
        print("✅ 抬升成功")
    else:
        print("⚠️  抬升返回非成功状态")
except Exception as e:
    print(f"❌ 抬升运动异常: {e}")

time.sleep(0.5)

# ---------------------------------------------------------------------------
# 4. 选取距离当前抬升后位置最近的检测 pose 作为放置目标
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("选取距离最近的检测目标...")
print(f"{'=' * 60}")

# 排除抬升前 pose 本身的检测（距离 < 0.05m 视为同一个点）
# 在剩余目标中选取距离最近的作为放置目标
EXCLUDE_DIST = 0.05  # 排除阈值（米）

closest_target = None
closest_dist = float("inf")
excluded_count = 0

for d in valid:
    pose = d["grasp_pose"]
    d_dist = dist_3d(pre_lift_pose[:3], pose[:3])

    if d_dist < EXCLUDE_DIST:
        print(f"  目标{d['target_num']}: grasp_pose {pose[:3]} — 距离 {d_dist:.4f}m [已排除 — 即抓取原点]")
        excluded_count += 1
        continue

    print(f"  目标{d['target_num']}: grasp_pose {pose[:3]} — 距离 {d_dist:.4f}m")
    if d_dist < closest_dist:
        closest_dist = d_dist
        closest_target = d

if excluded_count == len(valid):
    print("[ERROR] 所有检测目标均被排除（无有效放置目标）")
    sys.exit(1)

if closest_target is None:
    print("[ERROR] 无法选取目标")
    sys.exit(1)

place_pose = closest_target["grasp_pose"]
place_pose_xy_z_up = list(place_pose)
place_pose_xy_z_up[2] = place_pose[2] + 0.10

print(f"\n选定目标: 目标{closest_target['target_num']} (距当前位置 {closest_dist:.4f}m)")
print(f"  放置位 (原点):  {place_pose}")
print(f"  预置位 (Z+0.10): {place_pose_xy_z_up}")

# ---------------------------------------------------------------------------
# 5a. 前往预置位 (Z+0.10)
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print(f"步骤 5a: 前往预置位 (Z = {place_pose_xy_z_up[2]:.4f}m)")
print(f"{'=' * 60}")

try:
    status = motion.set_end_effector_pose(
        target_pose=place_pose_xy_z_up,
        end_effector_frame=target_chain,
        reference_frame=reference_frame,
        enable_collision_check=False,
        is_blocking=True,
        timeout=timeout_s,
        params=gm.Parameter(),
    )
    print_status(status)
    if status == gm.MotionStatus.SUCCESS:
        print("✅ 到达预置位")
    else:
        print("⚠️  预置位运动返回非成功状态")
except Exception as e:
    print(f"❌ 预置位运动异常: {e}")


print("\n停留 1s...")
time.sleep(1)

print("张开夹爪释放物体 (0.11m)...")
status = robot.set_gripper_command(
    G1JointGroup.left_gripper, 0.095, 0.05, 10, True
)
if status != ControlStatus.SUCCESS:
    print("  张开夹爪失败")
else:
    print("✅ 张开夹爪成功 — 物体已释放")

# ---------------------------------------------------------------------------
# 5b. 稳定 1s
# ---------------------------------------------------------------------------
print("\n稳定 1s...")
time.sleep(1)

# ---------------------------------------------------------------------------
# 5c. 下降到最终放置位
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print(f"步骤 5c: 下降到放置位 (Z = {place_pose[2]:.4f}m)")
print(f"{'=' * 60}")

try:
    status = motion.set_end_effector_pose(
        target_pose=place_pose,
        end_effector_frame=target_chain,
        reference_frame=reference_frame,
        enable_collision_check=False,
        is_blocking=True,
        timeout=timeout_s,
        params=gm.Parameter(),
    )
    print_status(status)
    if status == gm.MotionStatus.SUCCESS:
        print("✅ 到达放置位")
    else:
        print("⚠️  放置运动返回非成功状态")
except Exception as e:
    print(f"❌ 放置运动异常: {e}")

# ---------------------------------------------------------------------------
# 5d. 停留 1s + 张开夹爪释放
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 6. 清理
# ---------------------------------------------------------------------------
print("\n清理机器人资源...")
robot.request_shutdown()
robot.wait_for_shutdown()
robot.destroy()
print("完成！")
