import os
import cv2
from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

# ===================== 配置参数 =====================
MODEL_PATH = "./yecai_train_results/weights/best.pt"  # 训练好的模型路径
IMAGE_PATH = "./test_image.jpg"  # 待识别的野菜图片路径
SAVE_RESULT_PATH = "./predict_result.jpg"  # 识别结果保存路径
CONF_THRESHOLD = 0.5  # 置信度阈值（低于0.5的结果忽略）

# ===================== 识别主逻辑 =====================
def predict_yecai(image_path):
    # 1. 加载训练好的模型
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型文件不存在：{MODEL_PATH}，请先训练模型！")
        return

    model = YOLO(MODEL_PATH)
    print(f"✅ 成功加载模型：{MODEL_PATH}")

    # 2. 检查待识别图片
    if not os.path.exists(image_path):
        print(f"❌ 图片文件不存在：{image_path}，请检查路径！")
        return

    # 3. 执行识别推理
    print("\n🔍 正在识别野菜图片...")
    results = model(
        image_path,
        conf=CONF_THRESHOLD,  # 置信度阈值
        iou=0.45,             # IOU阈值
        imgsz=640,            # 推理图片尺寸
        device="cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") is None else 0  # 自动选设备
    )

    # 4. 解析识别结果
    result = results[0]
    print("\n📋 识别结果：")
    for box in result.boxes:
        cls_id = int(box.cls[0])  # 类别ID
        cls_name = result.names[cls_id]  # 类别名称
        conf = float(box.conf[0])  # 置信度
        x1, y1, x2, y2 = map(int, box.xyxy[0])  # 检测框坐标

        print(f"   🥬 野菜类型：{cls_name} | 置信度：{conf:.2%} | 位置：({x1},{y1})-({x2},{y2})")

    # 5. 绘制识别结果并保存
    annotated_img = result.plot()  # YOLO自动绘制检测框+类别+置信度
    cv2.imwrite(SAVE_RESULT_PATH, annotated_img)
    print(f"\n✅ 识别完成！结果图片保存至：{SAVE_RESULT_PATH}")

    # 6. 返回识别结果（供后续对接PyQt5界面）
    return {
        "classes": [result.names[int(box.cls[0])] for box in result.boxes],
        "confidences": [float(box.conf[0]) for box in result.boxes],
        "boxes": [list(map(int, box.xyxy[0])) for box in result.boxes],
        "image_path": SAVE_RESULT_PATH
    }

if __name__ == "__main__":
    # 示例：识别单张图片
    predict_yecai(IMAGE_PATH)