"""
G1 第二轮叠放脚本
==================
第一轮叠放完成后调用此脚本，识别已经堆叠两层的红牛罐，从别处抓取一个
放到堆叠的最上层，实现三层堆叠。

逻辑:
  1. 运行 YOLO 检测，生成 JSON
  2. 从检测结果中找到水平 (xy) 距离最近的两个罐子 → 识别为已堆叠的两层
     - 其中 Z 较高者 = 放置目标（上层罐子顶面，新罐子放其上）
  3. 排除这两个堆叠罐子，剩余中取置信度最高的作为抓取目标
  4. 抓取目标罐子
  5. 抬升 (0, 0, 0.40)
  6. 前往放置预置位（放置目标 + Z+0.10）
  7. 稳定 1s，下降到放置位
  8. 停留 1s，张开夹爪释放

用法:
    python3 /userdata/g1_round2_stacked.py
"""

import json
import math
import os
import subprocess
import sys
import time

DETECTION_SCRIPT = "/userdata/g1_left_arm_yolo_detection.py"
RESULTS_JSON = "/userdata/detection_results.json"
YOLO_PYTHON = "/home/galbot/miniconda3/envs/yolo/bin/python3"

EXCLUDE_DIST = 0.05  # 排除同一位置（m）


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def dist_xy(a, b):
    """水平 (xy) 欧氏距离"""
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def dist_3d(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2 + (a[2] - b[2])**2)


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
# 2. 读取检测结果
# ---------------------------------------------------------------------------
print("=" * 60)
print("步骤2: 分析检测结果，识别堆叠与抓取目标...")
print("=" * 60)

if not os.path.exists(RESULTS_JSON):
    print(f"[ERROR] 未找到: {RESULTS_JSON}")
    sys.exit(1)

with open(RESULTS_JSON, "r") as f:
    data = json.load(f)

detections = data.get("detections", [])
valid = [d for d in detections if d.get("grasp_pose") is not None]
if len(valid) < 3:
    print(f"[ERROR] 至少需要 3 个有效检测目标，当前只有 {len(valid)} 个")
    sys.exit(1)

print(f"有效检测目标: {len(valid)} 个\n")

# 列出所有目标的 pose
for d in valid:
    p = d["grasp_pose"]
    print(f"  目标{d['target_num']}: confidence={d['confidence']:.2%}, "
          f"pose=({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})")

# ---------------------------------------------------------------------------
# 3. 找到水平 (xy) 距离最近的两个罐子 → 识别为堆叠的两层
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤3: 寻找 XY 距离最近的两个罐子（堆叠对）...")
print(f"{'=' * 60}")

best_pair = None
best_xy_dist = float("inf")

for i in range(len(valid)):
    for j in range(i + 1, len(valid)):
        pi = valid[i]["grasp_pose"]
        pj = valid[j]["grasp_pose"]
        d_xy = dist_xy(pi[:3], pj[:3])
        tag = ""
        if d_xy < best_xy_dist:
            best_xy_dist = d_xy
            best_pair = (valid[i], valid[j])
            tag = " ← 当前最近"
        print(f"  目标{valid[i]['target_num']} ↔ 目标{valid[j]['target_num']}: "
              f"XY 距离 = {d_xy:.4f}m{tag}")

if best_pair is None:
    print("[ERROR] 无法找到堆叠对")
    sys.exit(1)

# 堆叠对中：Z 较高者 = 上层罐子 = 放置目标
stack_bottom, stack_top = best_pair
if stack_bottom["grasp_pose"][2] > stack_top["grasp_pose"][2]:
    stack_bottom, stack_top = stack_top, stack_bottom  # 确保 bottom < top

place_target = stack_top  # 上层罐子 = 放置目标
place_pose = place_target["grasp_pose"]

print(f"\n  堆叠对确认:")
print(f"    下层: 目标{stack_bottom['target_num']} (Z = {stack_bottom['grasp_pose'][2]:.4f}m)")
print(f"    上层: 目标{stack_top['target_num']} (Z = {stack_top['grasp_pose'][2]:.4f}m)")
print(f"    XY 距离: {best_xy_dist:.4f}m")
print(f"    Z 差: {stack_top['grasp_pose'][2] - stack_bottom['grasp_pose'][2]:.4f}m")
print(f"\n  ✅ 放置位 => 上层罐子: 目标{place_target['target_num']}")
print(f"     放置 pose: {place_pose}")

# ---------------------------------------------------------------------------
# 4. 排除堆叠对，从剩余中取置信度最高者作为抓取目标
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤4: 排除堆叠对，选取抓取目标...")
print(f"{'=' * 60}")

stack_ids = {stack_bottom["target_num"], stack_top["target_num"]}
remaining = [d for d in valid if d["target_num"] not in stack_ids]

if not remaining:
    print("[ERROR] 排除堆叠对后无剩余目标可供抓取")
    sys.exit(1)

remaining.sort(key=lambda d: d["confidence"], reverse=True)
grasp_target = remaining[0]
grasp_pose = grasp_target["grasp_pose"]

print(f"  候选目标:")
for d in remaining:
    tag = " ← 抓取目标" if d["target_num"] == grasp_target["target_num"] else ""
    print(f"    目标{d['target_num']}: confidence={d['confidence']:.2%}, "
          f"pose=({d['grasp_pose'][0]:.4f}, {d['grasp_pose'][1]:.4f}, {d['grasp_pose'][2]:.4f}){tag}")

print(f"\n  ✅ 抓取目标: 目标{grasp_target['target_num']} (置信度: {grasp_target['confidence']:.2%})")
print(f"     抓取 pose: {grasp_pose}")

# ---------------------------------------------------------------------------
# 5. 初始化机器人 + Motion
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤5: 初始化机器人...")
print(f"{'=' * 60}")

try:
    import galbot_sdk.g1 as gm
    from galbot_sdk.g1 import GalbotMotion, GalbotRobot, G1JointGroup, ControlStatus
except ImportError:
    print("[ERROR] 导入 galbot_sdk 失败，请检查 PYTHONPATH")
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

target_chain = "left_arm"
reference_frame = "base_link"
timeout_s = 10.0

# ---------------------------------------------------------------------------
# 6a. 张开夹爪
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤6a: 张开夹爪 (0.11m)...")
print(f"{'=' * 60}")

status = robot.set_gripper_command(
    G1JointGroup.left_gripper, 0.095, 0.05, 10, True
)
if status != ControlStatus.SUCCESS:
    print("  张开夹爪失败")
else:
    print("  张开夹爪成功")

# ---------------------------------------------------------------------------
# 6b. 左臂移动到抓取点
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤6b: 左臂移动到抓取点...")
print(f"{'=' * 60}")

print(f"  抓取 pose: {grasp_pose}")

try:
    status = motion.set_end_effector_pose(
        target_pose=grasp_pose,
        end_effector_frame=target_chain,
        reference_frame=reference_frame,
        enable_collision_check=False,
        is_blocking=True,
        timeout=timeout_s,
        params=gm.Parameter(),
    )
    print_status(status)
    if status == gm.MotionStatus.SUCCESS:
        print("✅ 到达抓取点！")
    else:
        print("⚠️  抓取运动返回非成功状态")
except Exception as e:
    print(f"❌ 抓取运动异常: {e}")

# ---------------------------------------------------------------------------
# 6c. 闭合夹爪抓取
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤6c: 停留 1s 后闭合夹爪...")
print(f"{'=' * 60}")

time.sleep(1)

print("闭合夹爪 (0.066m)...")
status = robot.set_gripper_command(
    G1JointGroup.left_gripper, 0.064, 0.05, 10, True
)
if status != ControlStatus.SUCCESS:
    print("  闭合夹爪失败")
else:
    print("✅ 闭合夹爪成功 — 已抓取")

# ---------------------------------------------------------------------------
# 6d. 抬升 (0, 0, 0.40)
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤6d: 抬升 (0, 0, 0.40)...")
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
    print(f"  当前末端 pose: {current_pose}")
except Exception as e:
    print(f"[ERROR] 获取末端 pose 异常: {e}")
    sys.exit(1)

pre_lift_pose = list(current_pose)
lift_pose = list(pre_lift_pose)
lift_pose[2] = pre_lift_pose[2] + 0.40

print(f"  抬升目标: {lift_pose}")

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

# ---------------------------------------------------------------------------
# 7a. 前往放置预置位（放置目标 + Z+0.10）
# ---------------------------------------------------------------------------
place_pose_up = list(place_pose)
place_pose_up[2] = place_pose[2] + 0.16

print(f"\n{'=' * 60}")
print("步骤7a: 前往放置预置位...")
print(f"{'=' * 60}")
print(f"  预置位 pose (Z+0.10): {place_pose_up}")

try:
    status = motion.set_end_effector_pose(
        target_pose=place_pose_up,
        end_effector_frame=target_chain,
        reference_frame=reference_frame,
        enable_collision_check=False,
        is_blocking=True,
        timeout=timeout_s,
        params=gm.Parameter(),
    )
    print_status(status)
    if status == gm.MotionStatus.SUCCESS:
        print("✅ 到达放置预置位")
    else:
        print("⚠️  预置位运动返回非成功状态")
except Exception as e:
    print(f"❌ 预置位运动异常: {e}")

# ---------------------------------------------------------------------------
# 7b. 稳定 1s
# ---------------------------------------------------------------------------
print(f"\n等待 1s 稳定...")
time.sleep(1)

# ---------------------------------------------------------------------------
# 7c. 下降到最终放置位
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("步骤7c: 下降到最终放置位...")
print(f"{'=' * 60}")
print(f"  放置位 pose: {place_pose}")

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
# 7d. 停留 1s + 张开夹爪释放
# ---------------------------------------------------------------------------
print(f"\n等待 1s...")
time.sleep(1)

print(f"\n{'=' * 60}")
print("张开夹爪释放物体 (0.11m)...")
print(f"{'=' * 60}")

status = robot.set_gripper_command(
    G1JointGroup.left_gripper, 0.11, 0.05, 10, True
)
if status != ControlStatus.SUCCESS:
    print("  张开夹爪失败")
else:
    print("✅ 张开夹爪成功 — 物体已释放")

# ---------------------------------------------------------------------------
# 8. 清理
# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print("清理机器人资源...")
print(f"{'=' * 60}")

robot.request_shutdown()
robot.wait_for_shutdown()
robot.destroy()
print("完成！")
