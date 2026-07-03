import os
import shutil
import random

# ===================== 配置参数（只改这里！） =====================
# 你【只有train】的原始数据集路径
ORIGINAL_TRAIN = "D:/PythonProgram/yecai/train"  # 你的原始train文件夹
# 拆分后保存的新文件夹（自动创建）
OUTPUT_DIR = "D:/PythonProgram/yecai/yecai_dataset"
# 拆分比例：训练80%，验证10%，测试10%
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
# =================================================================

def create_folder_structure(base_dir):
    """自动创建 train/valid/test + images/labels 文件夹"""
    subsets = ["train", "valid", "test"]
    for subset in subsets:
        os.makedirs(os.path.join(base_dir, subset, "images"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, subset, "labels"), exist_ok=True)

def split_dataset():
    # 1. 创建文件夹
    create_folder_structure(OUTPUT_DIR)
    
    # 2. 获取所有图片文件
    img_dir = os.path.join(ORIGINAL_TRAIN, "images")
    label_dir = os.path.join(ORIGINAL_TRAIN, "labels")
    
    # 支持的图片格式
    img_exts = (".jpg", ".jpeg", ".png", ".bmp")
    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(img_exts)]
    
    if len(img_files) == 0:
        print("❌ 未找到任何图片！")
        return
    
    # 3. 随机打乱
    random.seed(42)  # 固定随机种子，每次拆分结果一致
    random.shuffle(img_files)
    total = len(img_files)
    
    # 4. 计算拆分数量
    train_num = int(total * TRAIN_RATIO)
    val_num = int(total * VAL_RATIO)
    
    train_files = img_files[:train_num]
    val_files = img_files[train_num:train_num+val_num]
    test_files = img_files[train_num+val_num:]
    
    print(f"✅ 总数据：{total} 张")
    print(f"训练集：{len(train_files)} 张 | 验证集：{len(val_files)} 张 | 测试集：{len(test_files)} 张")

    # 5. 复制文件到对应文件夹
    def copy_files(files, subset):
        for img_name in files:
            # 复制图片
            src_img = os.path.join(img_dir, img_name)
            dst_img = os.path.join(OUTPUT_DIR, subset, "images", img_name)
            shutil.copy(src_img, dst_img)
            
            # 复制对应的标注文件
            label_name = os.path.splitext(img_name)[0] + ".txt"
            src_label = os.path.join(label_dir, label_name)
            dst_label = os.path.join(OUTPUT_DIR, subset, "labels", label_name)
            
            if os.path.exists(src_label):
                shutil.copy(src_label, dst_label)
            else:
                print(f"⚠️ 未找到标注：{label_name}")

    # 执行复制
    copy_files(train_files, "train")
    copy_files(val_files, "valid")
    copy_files(test_files, "test")
    
    print("\n🎉 数据集拆分完成！路径：", OUTPUT_DIR)

if __name__ == "__main__":
    split_dataset()