import os
import datetime
from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')

# ===================== 配置参数 =====================
MODEL_PATH = "D:\\PythonProgram\\yecai\\yolo11n.pt"
DATA_YAML_PATH = "D:\\PythonProgram\\yecai\\yecai.yaml"
EPOCHS = 50          # CPU训练延长到50轮，给模型足够时间收敛
IMG_SIZE = 640
BATCH_SIZE = 4       # CPU下batch调小到4，减少内存压力，收敛更稳
SAVE_DIR = f"D:\\PythonProgram\\yecai\\yecai_train_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

# ===================== 训练主函数 =====================
def train_yecai_model():
    # 1. 校验文件
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 模型不存在：{MODEL_PATH}")
        return
    if not os.path.exists(DATA_YAML_PATH):
        print(f"❌ YAML不存在：{DATA_YAML_PATH}")
        return

    # 2. 加载模型
    # 👉 如果是分割任务，请把yolo11n.pt换成yolo11n-seg.pt
    # model = YOLO("yolo11n-seg.pt")
    model = YOLO(MODEL_PATH)
    print(f"✅ 加载模型成功")

    # 3. 开始训练（优化后的参数）
    print(f"\n🚀 开始训练，结果保存至：{SAVE_DIR}")
    try:
        results = model.train(
            data=DATA_YAML_PATH,
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            save=True,
            project=SAVE_DIR,
            name="",
            augment=True,
            # 数据增强参数调整（适配小数据集，降低干扰）
            hsv_h=0.01,    # 降低HSV增强强度，避免颜色失真
            hsv_s=0.5,
            hsv_v=0.3,
            degrees=10,    # 降低旋转角度，避免野菜形态学偏
            fliplr=0.5,
            mosaic=0.5,    # 降低mosaic强度到0.5，减少背景噪声
            # 关键修改：打开验证，启用早停
            patience=10,   # 早停，连续10轮val不提升就停止，防止过拟合
            val=True,      # 必须打开！启用验证集评估
            split='val',
            # CPU训练优化
            device="cpu",
            workers=0,
            verbose=True,
            pretrained=True,
            # 小数据集训练优化
            optimizer="AdamW",  # 换用更稳定的AdamW优化器，CPU训练收敛更好
            lr0=0.001,          # 降低初始学习率，避免震荡
            lrf=0.01,
            warmup_epochs=3,    # 增加热身轮数，让模型稳定启动
            weight_decay=0.0005
        )
    except Exception as e:
        print(f"❌ 训练失败：{str(e)}")
        return

    # 训练完成，测试最佳模型
    best_model_path = os.path.join(SAVE_DIR, "train", "weights", "best.pt")
    if os.path.exists(best_model_path):
        print(f"\n🎉 训练完成！最佳模型：{best_model_path}")
        # 用测试集评估最终性能
        print("\n📊 测试集评估：")
        best_model = YOLO(best_model_path)
        metrics = best_model.val(data=DATA_YAML_PATH, split='test', conf=0.25)
        print(f"测试集mAP@0.5: {metrics.box.map50:.3f}")
    else:
        print(f"⚠️ 未找到最佳模型")

if __name__ == "__main__":
    train_yecai_model()