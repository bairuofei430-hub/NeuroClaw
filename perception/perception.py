import os
import time
from typing import Sequence, Dict, Tuple

try:
    import cv2
except ImportError:
    os.system("pip install opencv-python")
    import cv2

try:
    import numpy as np
except ImportError:
    os.system("pip install numpy")
    import numpy as np

try:
    from scipy.spatial.transform import Rotation as R
except ImportError:
    os.system("pip install scipy")
    from scipy.spatial.transform import Rotation as R

try:
    from ultralytics import YOLO
except ImportError:
    os.system("pip install ultralytics")
    from ultralytics import YOLO

from galbot_sdk.g1 import GalbotRobot, SensorType

# 全局加载 YOLO 模型，避免重复加载耗时
# 请确保当前目录下有 yolov8n.pt，或者替换为你训练好的模型路径
try:
    yolo_model = YOLO("/home/liyunze/moonbot/yolo/best.pt")
except Exception as e:
    print(f"YOLO 模型加载失败: {e}")

# ==========================================
# 图像解码模块
# ==========================================
def decode_compressed_image(compressed_image: dict) -> np.ndarray:
    """解码压缩图像数据"""
    if compressed_image["format"] == "rgb8":
        return decode_rgb_image(compressed_image["data"])
    elif compressed_image["format"] == "16UC1":
        return decode_depth_image(compressed_image)
    else:
        raise ValueError(f"Unsupport data format: {compressed_image['format']}")

def decode_rgb_image(image_data: bytes) -> np.ndarray:
    """解码 RGB 图像"""
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Fail to Decode RGB Image")
    return img

def decode_depth_image(image_data: dict) -> np.ndarray:
    """解码深度图像"""
    depth_img = np.frombuffer(image_data["data"], dtype=np.uint16).copy()

    if "height" not in image_data or "width" not in image_data:
        raise ValueError("Missing 'height' or 'width' in depth image metadata.")
    if image_data["height"] == 0 or image_data["width"] == 0:
        raise ValueError(f"Invalid 'height' or 'width' in depth image metadata.")

    depth_img = depth_img.reshape((image_data["height"], image_data["width"]))
    # 转换为实际物理距离（米）
    depth_img = depth_img.astype(np.float32) / image_data["depth_scale"]
    return depth_img

# ==========================================
# 视觉检测与坐标计算模块
# ==========================================
def get_3d_pose_from_vision(
    img: np.ndarray, 
    depth_img: np.ndarray, 
    camera_intrinsics: dict, 
    target_class: int = 0
) -> Sequence[float]:
    """
    使用 YOLO 检测目标，并结合真实相机内参，输出相机坐标系下的 3D 位姿。
    """
    # 1. YOLO 推理
    results = yolo_model(img, verbose=False)

    if len(results) == 0 or len(results[0].boxes) == 0:
        print("YOLO 未检测到任何目标")
        return None

    # 2. 提取目标框中心像素坐标 (u, v)
    target_box = None
    for box in results[0].boxes:
        if int(box.cls[0].item()) == target_class:
            target_box = box.xyxy[0].cpu().numpy()
            break

    if target_box is None:
        target_box = results[0].boxes[0].xyxy[0].cpu().numpy()

    u = int((target_box[0] + target_box[2]) / 2)
    v = int((target_box[1] + target_box[3]) / 2)
    print(f"[Vision] YOLO 目标中心像素坐标: (u={u}, v={v})")

    # 越界保护
    h, w = depth_img.shape
    if v < 0 or v >= h or u < 0 or u >= w:
        print("[Vision] 检测点超出深度图边界")
        return None

    # 3. 提取深度 Z (使用 5x5 邻域中值滤波抵抗死像素噪点)
    window_size = 5
    half_w = window_size // 2
    v_min, v_max = max(0, v - half_w), min(h, v + half_w + 1)
    u_min, u_max = max(0, u - half_w), min(w, u + half_w + 1)

    depth_roi = depth_img[v_min:v_max, u_min:u_max]
    valid_depths = depth_roi[(depth_roi > 0.0) & (~np.isnan(depth_roi))]

    if len(valid_depths) == 0:
        print("[Vision] 中心点附近未获取到有效的深度值")
        return None

    Z = np.median(valid_depths)
    print(f"[Vision] 目标有效物理深度 Z: {Z:.3f} m")

    # 4. 从 SDK 传入的字典中提取真实相机内参
    try:
        fx = camera_intrinsics['fx']
        fy = camera_intrinsics['fy']
        cx = camera_intrinsics['cx']
        cy = camera_intrinsics['cy']
    except KeyError:
        print("[Vision] 相机内参数据不完整，回退至默认参数")
        fx, fy, cx, cy = 600.0, 600.0, 640.0, 360.0

    # 5. 针孔相机几何模型转换 (2D 像素 -> 3D 相机坐标系)
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    # 组装为位姿 [x, y, z, qx, qy, qz, qw]，此处不计算旋转姿态，默认朝向
    object_pose_camera = [X, Y, Z, 0.0, 0.0, 0.0, 1.0]
    print(f"[Vision] 相机坐标系下 3D Pose: {object_pose_camera}")

    return object_pose_camera

def pose_camera_to_base(robot: GalbotRobot, pose_camera: Sequence[float]) -> Sequence[float]:
    """
    将相机坐标系下的 Pose 转换到机器人的 base_link 坐标系下
    """
    source_frame = "left_arm_camera_color_optical_frame"
    target_frame = "base_link"

    # 【调用 SDK】获取当前时刻，相机坐标系到 base_link 的空间变换关系
    transform_data = robot.get_transform(target_frame, source_frame)
    base_to_cam = transform_data[0]

    if base_to_cam is None:
        print("[Transform] 无法获取相机到 base_link 的 TF 变换")
        return None

    # 将平移和四元数转为 4x4 齐次变换矩阵
    base_to_cam_mat = np.eye(4)
    base_to_cam_mat[:3, :3] = R.from_quat(base_to_cam[3:]).as_matrix()
    base_to_cam_mat[:3, 3] = np.array(base_to_cam[:3])

    # 构造目标的齐次坐标矩阵
    pose_camera_mat = np.eye(4)
    pose_camera_mat[:3, :3] = R.from_quat(pose_camera[3:]).as_matrix()
    pose_camera_mat[:3, 3] = np.array(pose_camera[:3])

    # 矩阵乘法： T_base_to_object = T_base_to_cam * T_cam_to_object
    pose_base_mat = base_to_cam_mat @ pose_camera_mat

    # 提取转换后的平移和旋转
    base_xyz = pose_base_mat[:3, 3].tolist()
    # 简单抓取中通常重新规划夹爪朝向，这里保留原有的旋转处理(或者你也可以直接用 pose_base_mat 提四元数)
    base_quat = R.from_matrix(pose_base_mat[:3, :3]).as_quat().tolist()

    final_pose = base_xyz + base_quat
    return final_pose

# ==========================================
# 主流程
# ==========================================
def main():
    robot = GalbotRobot()

    # 初始化启用左臂的 RGB 和 Depth 相机
    enable_sensor_set = {
        SensorType.LEFT_ARM_CAMERA, 
        SensorType.LEFT_ARM_DEPTH_CAMERA
    } 
    robot.init(enable_sensor_set)
    print("机器人 SDK 初始化成功，等待传感器数据就绪...")
    time.sleep(3) # 等待硬件数据推流

    try:
        # 1. 【调用 SDK】获取左臂 RGB 图像数据
        rgb_data = robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA)
        # 2. 【调用 SDK】获取左臂深度图像数据
        depth_data = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
        # 3. 【调用 SDK】获取真实的相机内参矩阵 (用于后续 2D 转 3D)
        intrinsics = robot.get_camera_intrinsic(SensorType.LEFT_ARM_CAMERA)

        if not rgb_data or not depth_data or not intrinsics:
            print("未能完整获取图像或内参数据，请检查硬件。")
            return

        # 解码图像
        img = decode_compressed_image(rgb_data)
        depth_img = decode_compressed_image(depth_data)

        # 4. 执行视觉检测，输出相机坐标系位姿
        # target_class=0 代表检测 YOLO 中的 person (或你模型中定义的目标)
        object_pose_cam = get_3d_pose_from_vision(img, depth_img, intrinsics, target_class=0)

        if object_pose_cam is not None:
            # 5. 将相机坐标系转化为底盘 (base_link) 坐标系
            object_pose_base = pose_camera_to_base(robot, object_pose_cam)
            print(f"✅ 最终计算获得相对于 base_link 的目标抓取坐标: {object_pose_base}")
        else:
            print("❌ 视觉检测或深度计算失败，无法生成目标坐标。")

    except Exception as e:
        print(f"程序运行发生异常: {e}")

    finally:
        # 【调用 SDK】发送终止信号并释放硬件通信资源
        print("正在清理资源...")
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        print('资源释放完成')

if __name__=="__main__":
    main()