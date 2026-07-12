"""
G1 机械臂抓取执行脚本
======================
读取 /userdata/detection_results.json，选取置信度最高的目标，
控制左臂末端移动到该目标的抓取点。

用法:
    # 一键检测 + 抓取（内部自动调用检测脚本生成 JSON）
    python3 /userdata/g1_grasp_best_target.py

依赖:
    - 检测部分: 自动调用 g1_left_arm_yolo_detection.py（需 yolo conda 环境）
    - 抓取部分: galbot_sdk（系统 python 或 yolo 环境均可）
"""

import json
import os
import subprocess
import sys
import time

DETECTION_SCRIPT = "/userdata/g1_left_arm_yolo_detection.py"
RESULTS_JSON = "/userdata/detection_results.json"
YOLO_PYTHON = "/home/galbot/miniconda3/envs/yolo/bin/python3"

# ---------------------------------------------------------------------------
# 1. 运行检测脚本，生成检测结果 JSON
# ---------------------------------------------------------------------------
print("=" * 60)
print("步骤1: 运行 YOLO 检测...")
print("=" * 60)

result = subprocess.run([YOLO_PYTHON, DETECTION_SCRIPT], capture_output=True, text=True)
print(result.stdout)
if result.returncode != 0:
    print(f"[ERROR] 检测脚本执行失败:\n{result.stderr}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 2. 读取检测结果 JSON
# ---------------------------------------------------------------------------
print("=" * 60)
print("步骤2: 读取检测结果...")
print("=" * 60)

if not os.path.exists(RESULTS_JSON):
    print(f"[ERROR] 未找到检测结果文件: {RESULTS_JSON}")
    sys.exit(1)

with open(RESULTS_JSON, "r") as f:
    data = json.load(f)

detections = data.get("detections", [])
if not detections:
    print("[ERROR] 未检测到任何有效目标，无法执行抓取")
    sys.exit(1)

best = data["best_target"]
target_num = best["target_num"]
confidence = best["confidence"]
grasp_pose = best["grasp_pose"]

print(f"最佳目标: 目标{target_num} (置信度: {confidence:.2%})")
print(f"抓取 Pose: {grasp_pose}")

# ---------------------------------------------------------------------------
# 3. 初始化机器人 + Motion，执行抓取
# ---------------------------------------------------------------------------
print("=" * 60)
print("步骤3: 初始化机器人并执行抓取...")
print("=" * 60)

try:
    import galbot_sdk.g1 as gm
    from galbot_sdk.g1 import GalbotMotion, GalbotRobot, G1JointGroup, ControlStatus
except ImportError:
    print("[ERROR] 导入 galbot_sdk 失败，请检查 PYTHONPATH")
    sys.exit(1)

def print_status(status):
    if status == gm.MotionStatus.SUCCESS:
        print("  执行结果: SUCCESS — 成功")
    elif status == gm.MotionStatus.TIMEOUT:
        print("  执行结果: TIMEOUT — 执行超时")
    elif status == gm.MotionStatus.FAULT:
        print("  执行结果: FAULT — 发生故障")
    elif status == gm.MotionStatus.INVALID_INPUT:
        print("  执行结果: INVALID_INPUT — 输入参数非法")
    elif status == gm.MotionStatus.INIT_FAILED:
        print("  执行结果: INIT_FAILED — 初始化失败")
    elif status == gm.MotionStatus.IN_PROGRESS:
        print("  执行结果: IN_PROGRESS — 运动中")
    elif status == gm.MotionStatus.STOPPED_UNREACHED:
        print("  执行结果: STOPPED_UNREACHED — 停止但未到达")
    else:
        print(f"  执行结果: {status}")

# 初始化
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
# 3a. 先张开夹爪（防止运动时碰撞）
# ---------------------------------------------------------------------------
print("\n张开夹爪 (0.11m)...")
status = robot.set_gripper_command(
    G1JointGroup.left_gripper, 0.095, 0.05, 10, True
)
if status != ControlStatus.SUCCESS:
    print("  张开夹爪失败")
else:
    print("  张开夹爪成功")

# ---------------------------------------------------------------------------
# 3b. 左臂移动到抓取点
# ---------------------------------------------------------------------------
target_chain = "left_arm"
reference_frame = "base_link"
motion_timeout = 10.0

print(f"\n左臂移动到抓取点: {grasp_pose}")
print(f"  末端坐标系: {target_chain}")
print(f"  参考坐标系: {reference_frame}")
print(f"  超时: {motion_timeout}s")

try:
    status = motion.set_end_effector_pose(
        target_pose=grasp_pose,
        end_effector_frame=target_chain,
        reference_frame=reference_frame,
        enable_collision_check=False,
        is_blocking=True,
        timeout=motion_timeout,
        params=gm.Parameter(),
    )
    print_status(status)
    if status == gm.MotionStatus.SUCCESS:
        print("✅ 左臂成功到达抓取点！")
    else:
        print(f"⚠️  左臂运动返回非成功状态")
except Exception as e:
    print(f"❌ 抓取运动异常: {e}")

# ---------------------------------------------------------------------------
# 3c. 停留 1s 后闭合夹爪抓取
# ---------------------------------------------------------------------------
print("\n停留 1s...")
time.sleep(1)

print("闭合夹爪抓取 (0.066m)...")
status = robot.set_gripper_command(
    G1JointGroup.left_gripper, 0.063, 0.05, 10, True
)
if status != ControlStatus.SUCCESS:
    print("  闭合夹爪失败")
else:
    print("  闭合夹爪成功")

# ---------------------------------------------------------------------------
# 4. 清理
# ---------------------------------------------------------------------------
print("\n清理机器人资源...")
robot.request_shutdown()
robot.wait_for_shutdown()
robot.destroy()
print("完成！")
