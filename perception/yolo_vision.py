import os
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

try:
    from galbot_sdk.g1 import GalbotRobot, SensorType
except ImportError:
    print("import galbot_sdk failed, please install it first or check if it is in the PYTHONPATH")
    exit(1)

# ==========================================
# 导入我们刚刚分离出去的 YOLO 推理模块
# ==========================================
from yolo_detector import YoloDetector

def decode_compressed_image(compressed_image):
    if not compressed_image or "data" not in compressed_image:
        return None
    image_data = compressed_image["data"]
    if compressed_image["format"] == "rgb8":
        return decode_rgb_image(image_data)
    else:
        # 主程序只需要 RGB 图做展示和 YOLO 检测，这里简化去掉了 Depth 的解码
        return None

def decode_rgb_image(image_data):
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Fail to Decode RGB Image")
    return img

def main():
    # 1. 实例化我们的 YOLO 检测器 (在循环外，只加载一次)
    MODEL_PATH = "/home/liyunze/moonbot/yolo/best.pt"
    try:
        detector = YoloDetector(model_path=MODEL_PATH, conf_threshold=0.8, max_targets=4)
    except Exception:
        print("停止运行：模型初始化失败。")
        return

    # 2. 初始化机器人
    try:
        robot = GalbotRobot()
    except Exception as e:
        print("Galbot SDK Not Found. 请确保机器人在运行环境。")
        return

    enable_sensor_set = {SensorType.LEFT_ARM_CAMERA}
    robot.init(enable_sensor_set)

    print("🤖 机器人初始化成功，等待数据推流...")
    time.sleep(3) # 等待数据流稳定

    print("\n--- 视频流已启动 ---")
    print("请在图像窗口聚焦时，按下 'q' 键退出程序。")
    print("--------------------\n")

    # 3. 持续获取图像循环
    try:
        while True:
            # 取图
            rgb_image_data = robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA)

            if rgb_image_data:
                try:
                    img_rgb = decode_compressed_image(rgb_image_data)

                    if img_rgb is not None:
                        # ==========================================
                        # 核心调用：传入图片，获取四个目标的坐标列表
                        # ==========================================
                        targets = detector.detect(img_rgb)

                        # 遍历返回的目标坐标，进行绘制
                        for b in targets:
                            # 提取坐标
                            x1, y1, x2, y2 = b['x1'], b['y1'], b['x2'], b['y2']
                            cx, cy = b['cx'], b['cy']

                            # 绘制绿色的框
                            cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

                            # 绘制标签和置信度
                            text = f"{b['label']} {b['conf']:.2f}"
                            text_y = max(y1 - 10, 10)
                            cv2.putText(img_rgb, text, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                            # 绘制红色的中点
                            cv2.circle(img_rgb, (cx, cy), 5, (0, 0, 255), -1)

                        # 创建窗口并实时显示带有标注的图片
                        cv2.imshow("Robot Vision - YOLO Filtered", img_rgb)

                except Exception as e:
                    print(f"图像处理异常: {e}")

            # 监听键盘，按 'q' 退出
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                print("🛑 检测到退出指令，结束循环...")
                break

    except KeyboardInterrupt:
        print("\n用户终端中断运行。")
    finally:
        print("🧹 正在清理资源...")
        cv2.destroyAllWindows()
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        print('✅ 资源释放完成，程序退出')

if __name__=="__main__":
    main()