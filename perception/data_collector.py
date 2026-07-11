try:
    from galbot_sdk.g1 import GalbotRobot, SensorType
except ImportError:
    print("import galbot_sdk failed, please install it first or check if it is in the PYTHONPATH")
    exit(1)

import os
from datetime import datetime
import time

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

from typing import Dict

def decode_compressed_image(compressed_image):
    """
    decode CompressedImage image
    """
    if not compressed_image or "data" not in compressed_image:
        return None

    image_data = compressed_image["data"]
    if compressed_image["format"] == "rgb8":
        return decode_rgb_image(image_data)
    elif compressed_image["format"] == "16UC1":
        return decode_depth_image(compressed_image)
    else:
        raise ValueError(f"Unsupport data format: {compressed_image['format']}")

def decode_rgb_image(image_data):
    """decode rgb image"""
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Fail to Decode RGB Image")
    return img

def decode_depth_image(image_data):
    """decode depth image"""
    depth_img = np.frombuffer(image_data["data"], dtype=np.uint16).copy()
    if "height" not in image_data or "width" not in image_data:
        raise ValueError("Missing 'height' or 'width' in depth image metadata.")
    if image_data["height"] == 0 or image_data["width"] == 0:
        raise ValueError(f"Invalid 'height' ({image_data['height']}) or 'width' ({image_data['width']}) in depth image metadata.")
    depth_img = depth_img.reshape((image_data["height"], image_data["width"]))
    depth_img = depth_img.astype(np.float32) / image_data["depth_scale"]
    return depth_img


def main():
    # 1. 启动时建立时间戳文件夹
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(os.getcwd(), f"record_{timestamp_str}")
    os.makedirs(save_dir, exist_ok=True)
    print(f"✅ Images will be auto-saved every 5 seconds to directory: {save_dir}")

    # 2. 初始化机器人
    robot = GalbotRobot()
    enable_sensor_set = {
        SensorType.LEFT_ARM_CAMERA,       # Left arm RGB camera
        SensorType.LEFT_ARM_DEPTH_CAMERA, # Left arm depth camera
    }
    robot.init(enable_sensor_set)
    print("Initialization succeeded. Waiting for data...")
    time.sleep(3) # 等待数据流稳定

    print("\n--- Control Instructions ---")
    print("Auto-saving is ON (every 5 seconds).")
    print("Press 'q' in the image window to quit the program.")
    print("----------------------------\n")

    # 3. 循环变量与计时状态
    save_count = 0
    save_interval = 5.0 # 设置保存间隔为 5 秒
    last_save_time = time.time() # 初始化上一次保存的时间

    # 4. 主循环：自动计时保存与实时预览
    try:
        while True:
            # 获取数据
            rgb_image_data = robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA)
            depth_data = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)

            img_rgb = None
            img_depth_vis = None
            img_depth_raw = None

            # 处理 RGB
            if rgb_image_data:
                try:
                    img_rgb = decode_compressed_image(rgb_image_data)
                    cv2.imshow("RGB Live", img_rgb)
                except Exception as e:
                    pass # 忽略偶发的解码错误

            # 处理 深度图
            if depth_data and "data" in depth_data:
                try:
                    img_depth_raw = decode_compressed_image(depth_data)
                    img_depth_vis = cv2.normalize(img_depth_raw, None, 0, 255, cv2.NORM_MINMAX)
                    img_depth_vis = img_depth_vis.astype(np.uint8)
                    cv2.imshow("Depth Live", img_depth_vis)
                except Exception as e:
                    pass

            # ==========================================
            # 自动保存逻辑
            # ==========================================
            current_time = time.time()
            if current_time - last_save_time >= save_interval:
                if img_rgb is not None and img_depth_vis is not None:
                    # 拼接保存路径，保持命名规则不变
                    rgb_filename = os.path.join(save_dir, f"rgb_{save_count}.jpg")
                    depth_filename = os.path.join(save_dir, f"depth_{save_count}.jpg")

                    # 写入文件
                    cv2.imwrite(rgb_filename, img_rgb)
                    cv2.imwrite(depth_filename, img_depth_vis)

                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 📸 Auto-saved Frame {save_count}")

                    save_count += 1
                    last_save_time = current_time # 重置计时器
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ Sensor data not fully ready, skipping this interval.")
                    # 即使没数据也重置计时器，防止后续瞬间连续保存
                    last_save_time = current_time 

            # 注意：仍然需要 waitKey 来保持 OpenCV 窗口的正常刷新，并保留 'q' 键退出功能
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                print("🛑 Exiting loop...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        # 5. 安全清理资源
        print("Cleaning up resources...")
        cv2.destroyAllWindows()
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        print('✅ Resources released successfully')

if __name__=="__main__":
    main()