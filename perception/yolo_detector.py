import os
try:
    from ultralytics import YOLO
except ImportError:
    os.system("pip install ultralytics")
    from ultralytics import YOLO

class YoloDetector:
    def __init__(self, model_path="best.pt", conf_threshold=0.8, max_targets=4):
        """
        初始化 YOLO 检测器
        :param model_path: 模型权重路径
        :param conf_threshold: 置信度过滤阈值
        :param max_targets: 最终保留的最大目标数（从左到右）
        """
        print(f"🚀 正在初始化 YOLO 模块，加载模型: {model_path}...")
        try:
            self.model = YOLO(model_path)
            self.conf_threshold = conf_threshold
            self.max_targets = max_targets
            print("✅ YOLO 模型加载成功！")
        except Exception as e:
            print(f"❌ YOLO 模型加载失败: {e}")
            raise e

    def detect(self, img_array):
        """
        输入图像数组，执行检测、过滤、排序，返回结果列表
        :param img_array: cv2 读取的 numpy 图片数组
        :return: 包含目标信息的字典列表
        """
        if img_array is None:
            return []

        # 运行推理
        results = self.model(img_array, verbose=False)
        result = results[0]

        boxes_info = []
        if result.boxes:
            for box in result.boxes:
                # 1. 过滤置信度
                conf = float(box.conf[0])
                if conf < self.conf_threshold:
                    continue

                cls_id = int(box.cls[0])
                label = result.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # 计算中心点坐标
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                boxes_info.append({
                    'label': label, 
                    'conf': conf, 
                    'cx': cx, 
                    'cy': cy,
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
                })

        # 2. 按中心点 X 坐标从小到大排序 (从左到右)
        boxes_info.sort(key=lambda b: b['cx'])

        # 3. 只保留前 N 个 (默认 4 个)
        return boxes_info[:self.max_targets]