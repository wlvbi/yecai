import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFileDialog, QTextEdit, QFrame, QMessageBox
)
from PyQt5.QtGui import QPixmap, QFont, QImage
# 核心修正：移除QResizeEvent的显式导入，改用动态重写
from PyQt5.QtCore import Qt, QSize

# 导入YOLO模型（确保ultralytics已安装）
try:
    from ultralytics import YOLO
except ImportError:
    # 自动安装依赖（首次运行需要）
    os.system("pip install ultralytics opencv-python -i https://pypi.tuna.tsinghua.edu.cn/simple")
    from ultralytics import YOLO

# 野菜识别主窗口
class VegetableRecognitionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # 初始化模型（核心：加载训练好的权重）
        self.model = self.load_yolo_model()
        # 野菜类别名称（和训练时的yaml一致）
        self.class_names = ['Asparagus', 'Chickweed', 'Common Sow Thistle', 'Peppergrass', 'Wild Leek']
        # 中文类别名（提升用户体验）
        self.class_names_cn = {
            'Asparagus': '芦笋',
            'Chickweed': '繁缕',
            'Common Sow Thistle': '苦苣菜',
            'Peppergrass': '独行菜',
            'Wild Leek': '野韭菜'
        }
        # 特征描述（可根据实际需求补充）
        self.feature_desc = {
            'Asparagus': '茎干直立光滑，叶片退化成鳞片状，嫩茎可食用，富含膳食纤维。',
            'Chickweed': '茎纤细匍匐，叶片卵形对生，全草可食用，口感清甜。',
            'Common Sow Thistle': '叶片边缘具刺状尖齿，茎中空，可焯水后凉拌。',
            'Peppergrass': '叶片羽状分裂，花小白色，种子有胡椒味，可作调味料。',
            'Wild Leek': '叶片宽线形，有特殊葱香味，可替代韭菜烹饪。'
        }
        # 存储选中的图片路径和原始图片数据
        self.image_path = None
        self.current_image = None  # 存储当前显示的图片（路径/数组）
        # 初始化界面
        self.init_ui()

    # 加载YOLO模型（关键：替换为你的best.pt路径）
    def load_yolo_model(self):
        try:
            # 训练好的模型路径（根据实际路径修改！）
            model_path="best.pt"
            if not os.path.exists(model_path):
                # 备用：如果没有训练好的模型，先用预训练的yolov11n
                QMessageBox.warning(self, "警告", f"未找到训练好的模型：{model_path}\n将使用YOLOv11n预训练模型（识别效果有限）")
                model_path = "yolo11n.pt"
            
            # 加载模型
            model = YOLO(model_path)
            QMessageBox.information(self, "成功", "YOLO模型加载完成！")
            return model
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败：{str(e)}")
            return None

    # 初始化界面样式和控件（核心优化：自适应布局）
    def init_ui(self):
        # 窗口基础设置
        self.setWindowTitle("野菜识别系统")
        self.resize(900, 700)  # 初始大小
        self.setMinimumSize(800, 600)  # 设置最小窗口尺寸，避免缩太小
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f8f9fa;
            }
            QPushButton {
                background-color: #28a745;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 10px 20px;
                font-size: 15px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #218838;
            }
            QPushButton:disabled {
                background-color: #6c757d;
                color: #e9ecef;
            }
            QLabel {
                font-size: 14px;
                color: #212529;
            }
            QTextEdit {
                border: 1px solid #dee2e6;
                border-radius: 8px;
                padding: 12px;
                font-size: 14px;
                background-color: white;
                line-height: 1.6;
            }
            QFrame {
                border: 2px dashed #adb5bd;
                border-radius: 10px;
                background-color: white;
                padding: 10px;
            }
            QScrollBar:vertical {
                width: 8px;
                background-color: #f1f3f5;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background-color: #adb5bd;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #868e96;
            }
        """)

        # 中心容器
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(30, 30, 30, 30)

        # 1. 标题区域（固定高度）
        title_label = QLabel("野菜识别系统")
        title_font = QFont()
        title_font.setPointSize(24)
        title_font.setBold(True)
        title_font.setFamily("Microsoft YaHei")
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFixedHeight(50)  # 固定标题高度
        main_layout.addWidget(title_label)

        # 2. 按钮区域（固定高度）
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(20)
        btn_layout.setContentsMargins(50, 0, 50, 0)

        # 上传图片按钮
        self.upload_btn = QPushButton("上传图片")
        self.upload_btn.clicked.connect(self.upload_image)
        self.upload_btn.setFixedHeight(45)  # 固定按钮高度
        self.upload_btn.setMinimumWidth(120)
        btn_layout.addWidget(self.upload_btn)

        # 识别按钮（默认禁用，选图后启用）
        self.recog_btn = QPushButton("开始识别")
        self.recog_btn.clicked.connect(self.recognition)
        self.recog_btn.setDisabled(True)
        self.recog_btn.setFixedHeight(45)  # 固定按钮高度
        self.recog_btn.setMinimumWidth(120)
        btn_layout.addWidget(self.recog_btn)

        # 按钮容器（固定高度）
        btn_container = QWidget()
        btn_container.setLayout(btn_layout)
        btn_container.setFixedHeight(60)  # 固定按钮区域高度
        main_layout.addWidget(btn_container)

        # 3. 图片展示区域（核心：自适应拉伸）
        self.image_frame = QFrame()
        self.image_frame.setStyleSheet("""
            QFrame {
                border: 2px dashed #adb5bd;
                border-radius: 10px;
                background-color: #ffffff;
                padding: 0px;
            }
        """)
        image_layout = QVBoxLayout(self.image_frame)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(0)

        # 图片预览标签（设置缩放策略）
        self.image_label = QLabel("未选择图片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("color: #6c757d; font-size: 16px;")
        # 关键：关闭自动填充，手动控制比例
        self.image_label.setScaledContents(False)
        image_layout.addWidget(self.image_label)

        # 关键：设置图片区域为可拉伸（占满剩余空间）
        main_layout.addWidget(self.image_frame, stretch=1)

        # 4. 识别结果标题（固定高度）
        result_label = QLabel("识别结果：")
        result_font = QFont()
        result_font.setBold(True)
        result_font.setPointSize(15)
        result_label.setFont(result_font)
        result_label.setFixedHeight(30)  # 固定标题高度
        main_layout.addWidget(result_label)

        # 5. 识别结果展示（固定高度）
        self.result_text = QTextEdit()
        self.result_text.setFixedHeight(180)  # 固定结果区域高度
        self.result_text.setPlaceholderText("识别结果将显示在这里...")
        self.result_text.setReadOnly(True)  # 只读，禁止编辑
        main_layout.addWidget(self.result_text)

    # 重写窗口大小改变事件（核心：兼容所有PyQt5版本）
    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 如果有图片显示，重新缩放适配新窗口大小
        if self.current_image is not None:
            self.show_image(self.current_image)

    # 上传图片功能（优化显示）
    def upload_image(self):
        # 打开文件选择框，限定图片格式
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            self.image_path = file_path
            self.current_image = file_path  # 保存当前图片路径
            # 显示原图（缩放适配展示区域）
            self.show_image(file_path)
            self.recog_btn.setDisabled(False)  # 启用识别按钮
            self.result_text.clear()  # 清空上次识别结果

    # 显示图片（核心优化：保持比例 + 自适应拉伸）
    def show_image(self, image_path_or_array):
        """支持路径或OpenCV数组显示，保持图片比例，无裁剪"""
        # 保存当前图片数据，用于窗口拉伸时重新渲染
        self.current_image = image_path_or_array
        
        if isinstance(image_path_or_array, str):
            # 路径转QPixmap
            pixmap = QPixmap(image_path_or_array)
        else:
            # OpenCV数组（BGR）转QImage（RGB）
            rgb_image = cv2.cvtColor(image_path_or_array, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
        
        # 关键优化：保持图片比例，无裁剪（留白显示）
        # 获取图片框的可用尺寸（去除边框）
        frame_rect = self.image_frame.contentsRect()
        target_size = frame_rect.size()
        
        # 缩放图片：保持原始比例，适配图片框（不裁剪，留白）
        scaled_pixmap = pixmap.scaled(
            target_size,
            Qt.KeepAspectRatio,  # 核心：保持比例，不裁剪，留白
            Qt.SmoothTransformation  # 平滑缩放，避免模糊
        )
        
        # 居中显示（留白在两侧/上下）
        self.image_label.setPixmap(scaled_pixmap)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setText("")

    # 核心：AI识别功能
    def recognition(self):
        if not self.image_path:
            self.result_text.setText("错误：请先上传图片！")
            return
        
        if self.model is None:
            QMessageBox.critical(self, "错误", "模型未加载，无法识别！")
            return
        
        try:
            # 1. 执行YOLO推理
            results = self.model(self.image_path)
            
            # 2. 解析识别结果
            result_text = f"图片名称：{os.path.basename(self.image_path)}\n\n"
            has_detection = False
            
            # 遍历检测结果
            for r in results:
                boxes = r.boxes
                if boxes is not None and len(boxes) > 0:
                    has_detection = True
                    # 绘制标注框（在图片上显示识别结果）
                    annotated_img = r.plot()  # YOLO内置绘制函数
                    self.current_image = annotated_img  # 保存标注后的图片
                    self.show_image(annotated_img)  # 显示标注后的图片
                    
                    # 解析每个检测框
                    for box in boxes:
                        # 类别ID和置信度
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0]) * 100
                        
                        # 类别名称（中英文）
                        cls_name_en = self.class_names[cls_id] if cls_id < len(self.class_names) else f"未知类别({cls_id})"
                        cls_name_cn = self.class_names_cn.get(cls_name_en, cls_name_en)
                        
                        # 特征描述
                        desc = self.feature_desc.get(cls_name_en, "暂无特征描述")
                        
                        # 拼接结果文本
                        result_text += f"✅ 识别出：{cls_name_cn}（{cls_name_en}）\n"
                        result_text += f"📊 置信度：{conf:.1f}%\n"
                        result_text += f"📝 特征描述：{desc}\n\n"
                else:
                    result_text += "❌ 未识别到任何野菜！\n"
            
            # 3. 处理无检测结果的情况
            if not has_detection:
                result_text += "\n建议：确认图片中包含野菜，或调整图片角度/清晰度后重试。"
            
            # 4. 显示结果
            self.result_text.setText(result_text)
            
        except Exception as e:
            # 异常处理
            error_msg = f"识别出错：{str(e)}\n\n请检查：\n1. 图片是否损坏\n2. 模型文件是否正常\n3. 依赖库是否安装完整"
            self.result_text.setText(error_msg)
            QMessageBox.warning(self, "识别失败", error_msg)

# 程序入口
if __name__ == "__main__":
    app = QApplication(sys.argv)
    # 设置全局字体（避免中文乱码）
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    window = VegetableRecognitionWindow()
    window.show()
    sys.exit(app.exec_())