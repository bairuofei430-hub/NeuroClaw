import time
import galbot_sdk.g1 as gm
from galbot_sdk.g1 import GalbotMotion, GalbotRobot, G1JointGroup, ControlStatus

# 全局单例实例（只创建，不init）
motion = GalbotMotion()
robot = GalbotRobot()

# 公共运动参数
custom_param = gm.Parameter()
reference_frame = "base_link"
end_effector_frame = "left_arm"
target_chain = "left_arm"
motion_timeout = 10.0
APPROACH_OFFSET_X = -0.1
LIFT_OFFSET_Z = 0.3
PRE_PLACE_OFFSET_Z = 0.1
init_pose = [0.16386115540312166, 0.3510144346217165, 0.7715703591048206, 0, 0, 0, 1]

def printStatus(status):
    if (status == gm.MotionStatus.SUCCESS):
        print("Execution result: SUCCESS, execution successful")
    elif (status == gm.MotionStatus.TIMEOUT):
        print("Execution result: TIMEOUT, execution timed out")
    elif (status == gm.MotionStatus.FAULT):
        print("Execution result: FAULT, a fault occurred and execution cannot continue")
    elif (status == gm.MotionStatus.INVALID_INPUT):
        print("Execution result: INVALID_INPUT, input parameters do not meet requirements")
    elif (status == gm.MotionStatus.INIT_FAILED):
        print("Execution result: INIT_FAILED, failed to create internal communication components")
    elif (status == gm.MotionStatus.IN_PROGRESS):
        print("Execution result: IN_PROGRESS, in motion but not yet in position")
    elif (status == gm.MotionStatus.STOPPED_UNREACHED):
        print("Execution result: STOPPED_UNREACHED, stopped but target not reached")
    elif (status == gm.MotionStatus.DATA_FETCH_FAILED):
        print("Execution result: DATA_FETCH_FAILED, failed to fetch data")
    elif (status == gm.MotionStatus.PUBLISH_FAIL):
        print("Execution result: PUBLISH_FAIL, data transmission failed")
    elif (status == gm.MotionStatus.COMM_DISCONNECTED):
        print("Execution result: COMM_DISCONNECTED, connection failed")

def go_to_position(pose, step):
    try:
        status = motion.set_end_effector_pose(
            target_pose=pose,
            end_effector_frame=end_effector_frame,
            reference_frame=reference_frame,
            enable_collision_check=False,
            is_blocking=False,
            timeout=motion_timeout,
            params=custom_param
        )
        printStatus(status)
        assert status == gm.MotionStatus.SUCCESS, "Set end-effector pose failed"
        print(f"✅ End-effector pose set succeeded: status={status}; step:{step}")
        time.sleep(motion_timeout + 1.0)
        status, cPose = motion.get_end_effector_pose_on_chain(
            chain_name="left_arm",
            frame_id="EndEffector",
            reference_frame="base_link"
        )
        print(f"✅ End-effector pose fetched succeeded: status={status}; pose={cPose}")
    except Exception as e:
        print(f"❌ End-effector pose setting exception: {e}")

def operate_gripper(open: bool):
    distance = 0.1 if open else 0.05
    status = robot.set_gripper_command(
        G1JointGroup.left_gripper, distance, 0.05, 10, True
    )
    if status != ControlStatus.SUCCESS:
        print(f"Set gripper failed; distance:{distance}")
    else:
        print('Set gripper success')
    time.sleep(1)

def pick_and_place(pick_pose: list, place_pose: list):
    """单次抓取放置流程，调用前必须先完成 motion.init()、robot.init()"""
    print("\n========== 开始执行取放搬运流程 ==========")
    go_to_position(init_pose, "step1: go to init position")

    before_pick = pick_pose.copy()
    before_pick[0] += APPROACH_OFFSET_X
    go_to_position(before_pick, "step2: go to before pick position")

    operate_gripper(True)
    go_to_position(pick_pose, "step3: go to pick position")
    operate_gripper(False)

    after_pick_pose = pick_pose.copy()
    after_pick_pose[2] += LIFT_OFFSET_Z
    go_to_position(after_pick_pose, "step4: go to after-pick lift position")

    pre_place = place_pose.copy()
    pre_place[2] += PRE_PLACE_OFFSET_Z
    go_to_position(pre_place, "step5: go to pre-place position")
    go_to_position(place_pose, "step6: go to place position")
    time.sleep(1)
    operate_gripper(True)
    go_to_position(init_pose, "step7: back to init position")
    print("========== 单次取放流程执行完成 ==========\n")

# 提供统一初始化函数，给main调用
def robot_initialize(enable_sensor_set=None) -> bool:
    """统一初始化运动+机器人，返回是否全部成功"""
    m_ok = motion.init()
    r_ok = robot.init(enable_sensor_set) if enable_sensor_set is not None else robot.init()
    time.sleep(1)
    print(f"Motion init: {m_ok}, Robot init: {r_ok}")
    return m_ok and r_ok

def robot_shutdown():
    """统一释放资源"""
    robot.request_shutdown()
    robot.wait_for_shutdown()
    robot.destroy()
