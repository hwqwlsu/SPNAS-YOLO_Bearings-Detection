import sys
import argparse
import cv2
import os
import time
import yaml
from pathlib import Path

import numpy as np
import torch
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QLabel, QFileDialog,
    QVBoxLayout, QHBoxLayout, QWidget, QFrame, QGridLayout, QGroupBox,
    QSizePolicy, QSpacerItem, QGraphicsDropShadowEffect
)
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor, QPainter, QBrush, QPen, QFontDatabase, QIcon
from PyQt5.QtCore import Qt, QSize, QTimer

from ultralytics import YOLO

os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = '/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms'


def load_data_config(yaml_path="data.yaml"):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data


class Detector:
    def __init__(self, weight_path, class_names, conf_threshold=0.3, iou_threshold=0.5):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(weight_path)
        self.model.to(self.device)
        self.class_names = class_names
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, img_bgr):
        results = self.model(
            img_bgr,
            verbose=False,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device
        )

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return img_bgr, 0

        boxes = result.boxes
        num_objects = len(boxes.cls)

        for i in range(num_objects):
            cls_id = int(boxes.cls[i])
            conf = float(boxes.conf[i])
            xyxy = boxes.xyxy[i].cpu().numpy().astype(np.int32)

            xmin, ymin, xmax, ymax = xyxy
            cv2.rectangle(img_bgr, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)

            label = f"{self.class_names[cls_id]} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(img_bgr, (xmin, ymin - th - baseline - 5), (xmin + tw + 5, ymin), (0, 0, 255), -1)
            cv2.putText(img_bgr, label, (xmin + 2, ymin - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.putText(img_bgr, f"Count: {num_objects}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        return img_bgr, num_objects


class StatusIndicator(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self._color = QColor("#22c55e")
        self.setStyleSheet("background: transparent;")

    def set_color(self, color_hex):
        self._color = QColor(color_hex)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QBrush(self._color))
        painter.setPen(QPen(self._color.darker(120), 1))
        painter.drawEllipse(1, 1, 6, 6)
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.video_active = False
        self.camera_active = False

        self.setWindowTitle("轴承缺陷检测系统")
        self.setMinimumSize(1200, 800)
        self.resize(1360, 860)
        self.center_window()

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        left_panel = self.create_left_panel()
        main_layout.addWidget(left_panel, 1)

        right_panel = self.create_right_panel()
        main_layout.addWidget(right_panel, 3)

        self.setStyleSheet(self.get_stylesheet())

    def add_shadow(self, widget, blur=12, x=0, y=2):
        effect = QGraphicsDropShadowEffect(self)
        effect.setBlurRadius(blur)
        effect.setXOffset(x)
        effect.setYOffset(y)
        effect.setColor(QColor(0, 0, 0, 50))
        widget.setGraphicsEffect(effect)

    def create_left_panel(self):
        panel = QFrame()
        panel.setObjectName("leftPanel")
        layout = QVBoxLayout(panel)
        layout.setSpacing(16)
        layout.setContentsMargins(18, 20, 18, 20)
        self.add_shadow(panel)

        title_frame = QFrame()
        title_frame.setObjectName("titleFrame")
        title_layout = QVBoxLayout(title_frame)
        title_layout.setContentsMargins(0, 0, 0, 10)
        title_layout.setSpacing(2)

        title = QLabel("检测控制台")
        title.setObjectName("panelTitle")
        title.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(title)

        subtitle = QLabel("Bearing Defect Detection")
        subtitle.setObjectName("panelSubtitle")
        subtitle.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(subtitle)

        layout.addWidget(title_frame)

        btn_group = QGroupBox("检测模式")
        btn_group.setObjectName("btnGroup")
        btn_layout = QVBoxLayout(btn_group)
        btn_layout.setSpacing(10)
        btn_layout.setContentsMargins(14, 16, 14, 14)

        self.btn_image = QPushButton("  图片检测")
        self.btn_video = QPushButton("  视频检测")
        self.btn_camera = QPushButton("  摄像头检测")

        self.btn_image.setObjectName("btnPrimary")
        self.btn_video.setObjectName("btnSecondary")
        self.btn_camera.setObjectName("btnSecondary")

        for btn in (self.btn_image, self.btn_video, self.btn_camera):
            btn.setFixedHeight(44)
            btn.setCursor(Qt.PointingHandCursor)
            btn_layout.addWidget(btn)

        self.btn_image.clicked.connect(self.on_image_click)
        self.btn_video.clicked.connect(self.on_video_click)
        self.btn_camera.clicked.connect(self.on_camera_click)

        btn_layout.addStretch()
        layout.addWidget(btn_group)

        info_group = QGroupBox("系统状态")
        info_group.setObjectName("infoGroup")
        info_layout = QVBoxLayout(info_group)
        info_layout.setSpacing(10)
        info_layout.setContentsMargins(14, 16, 14, 14)

        device_text = "GPU" if torch.cuda.is_available() else "CPU"
        device_color = "#3b82f6" if torch.cuda.is_available() else "#f59e0b"

        self.device_row = self._create_info_row("运行设备", device_text, device_color)
        info_layout.addLayout(self.device_row)

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        status_label_text = QLabel("当前状态")
        status_label_text.setObjectName("infoText")
        self.status_indicator = StatusIndicator()
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("statusLabel")
        status_row.addWidget(status_label_text)
        status_row.addWidget(self.status_indicator)
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        info_layout.addLayout(status_row)

        info_layout.addStretch()
        layout.addWidget(info_group)

        stats_group = QGroupBox("实时数据")
        stats_group.setObjectName("statsGroup")
        stats_layout = QVBoxLayout(stats_group)
        stats_layout.setSpacing(12)
        stats_layout.setContentsMargins(14, 16, 14, 14)

        self.count_value = QLabel("0")
        self.count_value.setObjectName("countValue")
        self.count_value.setAlignment(Qt.AlignCenter)
        stats_layout.addWidget(self.count_value)

        self.count_unit = QLabel("缺陷数量")
        self.count_unit.setObjectName("countUnit")
        self.count_unit.setAlignment(Qt.AlignCenter)
        stats_layout.addWidget(self.count_unit)

        stats_layout.addSpacing(8)

        time_row = QHBoxLayout()
        time_row.setSpacing(6)
        time_icon = QLabel("耗时")
        time_icon.setObjectName("infoText")
        self.time_label = QLabel("-- ms")
        self.time_label.setObjectName("timeLabel")
        time_row.addWidget(time_icon)
        time_row.addWidget(self.time_label)
        time_row.addStretch()
        stats_layout.addLayout(time_row)

        stats_layout.addStretch()
        layout.addWidget(stats_group)

        layout.addStretch()
        return panel

    def _create_info_row(self, label, value, value_color="#9ca3af"):
        row = QHBoxLayout()
        row.setSpacing(8)
        lbl = QLabel(label)
        lbl.setObjectName("infoText")
        val = QLabel(value)
        val.setObjectName("infoValue")
        val.setStyleSheet(f"color: {value_color};")
        row.addWidget(lbl)
        row.addWidget(val)
        row.addStretch()
        return row

    def create_right_panel(self):
        panel = QFrame()
        panel.setObjectName("rightPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)
        self.add_shadow(panel)

        header = QFrame()
        header.setObjectName("headerFrame")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 10)

        header_left = QVBoxLayout()
        header_left.setSpacing(2)
        main_title = QLabel("轴承缺陷检测系统")
        main_title.setObjectName("mainTitle")
        sub_title = QLabel("基于YOLO的轴承表面缺陷智能检测")
        sub_title.setObjectName("subTitle")
        header_left.addWidget(main_title)
        header_left.addWidget(sub_title)

        header_layout.addLayout(header_left)
        header_layout.addStretch()

        version_label = QLabel("v1.0")
        version_label.setObjectName("versionLabel")
        version_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header_layout.addWidget(version_label)

        layout.addWidget(header)

        self.image_frame = QFrame()
        self.image_frame.setObjectName("imageFrame")
        frame_layout = QVBoxLayout(self.image_frame)
        frame_layout.setContentsMargins(10, 10, 10, 10)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(800, 500)
        self.image_label.setText("请点击左侧按钮选择图片、视频或启动摄像头")
        self.image_label.setObjectName("placeholderLabel")

        frame_layout.addWidget(self.image_label)
        layout.addWidget(self.image_frame, 1)

        footer = QFrame()
        footer.setObjectName("footerFrame")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 6, 0, 0)
        footer_layout.setSpacing(16)

        tip1 = QLabel("图片: JPG / PNG / BMP")
        tip1.setObjectName("tipLabel")
        tip2 = QLabel("视频: MP4 / AVI")
        tip2.setObjectName("tipLabel")
        tip3 = QLabel("模型: YOLOv8")
        tip3.setObjectName("tipLabel")

        footer_layout.addWidget(tip1)
        footer_layout.addWidget(tip2)
        footer_layout.addWidget(tip3)
        footer_layout.addStretch()

        layout.addWidget(footer)

        return panel

    def get_stylesheet(self):
        return """
            QMainWindow {
                background-color: #121418;
            }
            QWidget {
                font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
            }

            #leftPanel {
                background-color: #1a1d24;
                border-radius: 6px;
                border: 1px solid #252931;
            }
            #titleFrame {
                border-bottom: 1px solid #252931;
            }
            #panelTitle {
                font-size: 18px;
                font-weight: 700;
                color: #e2e4e9;
                padding: 2px;
            }
            #panelSubtitle {
                font-size: 10px;
                color: #5a6072;
                letter-spacing: 1px;
                text-transform: uppercase;
                padding-bottom: 2px;
            }

            QGroupBox {
                font-size: 12px;
                font-weight: 600;
                color: #7a8196;
                border: 1px solid #252931;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 6px;
                background-color: #1e2129;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }
            #btnGroup {
                background-color: #1e2129;
            }
            #infoGroup {
                background-color: #1e2129;
            }
            #statsGroup {
                background-color: #1e2129;
            }

            QPushButton {
                border-radius: 4px;
                font-size: 13px;
                font-weight: 600;
                padding-left: 14px;
                padding-right: 14px;
                border: none;
            }
            #btnPrimary {
                background-color: #2563eb;
                color: #ffffff;
            }
            #btnPrimary:hover {
                background-color: #3b82f6;
            }
            #btnPrimary:pressed {
                background-color: #1d4ed8;
            }
            #btnSecondary {
                background-color: #252931;
                color: #9ca3af;
                border: 1px solid #2f3541;
            }
            #btnSecondary:hover {
                background-color: #2f3541;
                color: #d1d5db;
                border: 1px solid #3b4252;
            }
            #btnSecondary:pressed {
                background-color: #1e2129;
            }

            #infoText {
                font-size: 12px;
                color: #6b7280;
                font-weight: 500;
            }
            #infoValue {
                font-size: 12px;
                font-weight: 600;
            }
            #statusLabel {
                font-size: 12px;
                color: #22c55e;
                font-weight: 600;
            }
            #statusLabel[status="running"] {
                color: #f59e0b;
            }
            #statusLabel[status="error"] {
                color: #ef4444;
            }

            #countValue {
                font-size: 40px;
                font-weight: 700;
                color: #ef4444;
            }
            #countUnit {
                font-size: 11px;
                color: #5a6072;
                letter-spacing: 1px;
            }
            #timeLabel {
                font-size: 13px;
                color: #9ca3af;
                font-weight: 600;
            }

            #rightPanel {
                background-color: #1a1d24;
                border-radius: 6px;
                border: 1px solid #252931;
            }
            #headerFrame {
                border-bottom: 1px solid #252931;
            }
            #mainTitle {
                font-size: 20px;
                font-weight: 700;
                color: #e2e4e9;
            }
            #subTitle {
                font-size: 12px;
                color: #5a6072;
                font-weight: 400;
            }
            #versionLabel {
                font-size: 11px;
                color: #4b5163;
                font-weight: 600;
                background-color: #121418;
                padding: 3px 10px;
                border-radius: 4px;
            }

            #imageFrame {
                background-color: #121418;
                border: 1px solid #252931;
                border-radius: 4px;
            }
            #placeholderLabel {
                color: #4b5163;
                font-size: 14px;
                font-weight: 500;
            }

            #footerFrame {
                border-top: 1px solid #252931;
            }
            #tipLabel {
                font-size: 11px;
                color: #4b5163;
                background-color: #121418;
                padding: 4px 10px;
                border-radius: 4px;
            }
        """

    def center_window(self):
        screen = QApplication.desktop().screenGeometry()
        size = self.geometry()
        x = (screen.width() - size.width()) // 2
        y = (screen.height() - size.height()) // 2
        self.move(x, y)

    def update_status(self, text, status="normal"):
        self.status_label.setText(text)
        self.status_label.setProperty("status", status)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

        color_map = {
            "normal": "#22c55e",
            "running": "#f59e0b",
            "error": "#ef4444"
        }
        self.status_indicator.set_color(color_map.get(status, "#22c55e"))
        QApplication.processEvents()

    def show_image(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)

        label_w = self.image_label.width() - 20
        label_h = self.image_label.height() - 20
        scaled = pixmap.scaled(label_w, label_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)
        self.image_label.setObjectName("")
        self.image_label.setStyleSheet("")

    def on_image_click(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not file_path:
            return

        self.update_status("正在检测...", "running")
        start_time = time.time()

        img = cv2.imread(file_path)
        if img is None:
            self.update_status("无法读取图片", "error")
            return

        result_img, count = self.detector.detect(img)
        elapsed = time.time() - start_time

        self.show_image(result_img)
        self.count_value.setText(str(count))
        self.time_label.setText(f"{elapsed * 1000:.1f} ms")
        self.update_status("检测完成", "normal")

    def on_video_click(self):
        if self.video_active:
            self.video_active = False
            self.btn_video.setText("  视频检测")
            self.btn_video.setObjectName("btnSecondary")
            self.btn_video.style().unpolish(self.btn_video)
            self.btn_video.style().polish(self.btn_video)
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "",
            "Videos (*.mp4 *.avi *.mov *.mkv)"
        )
        if not file_path:
            return

        self.video_active = True
        self.btn_video.setText("  停止检测")
        self.btn_video.setObjectName("btnPrimary")
        self.btn_video.style().unpolish(self.btn_video)
        self.btn_video.style().polish(self.btn_video)
        self.update_status("视频检测中...", "running")

        cap = cv2.VideoCapture(file_path)
        frame_count = 0

        while self.video_active and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            result_img, count = self.detector.detect(frame)
            self.show_image(result_img)
            self.count_value.setText(str(count))
            frame_count += 1

            QApplication.processEvents()
            time.sleep(0.03)

        cap.release()
        self.video_active = False
        self.btn_video.setText("  视频检测")
        self.btn_video.setObjectName("btnSecondary")
        self.btn_video.style().unpolish(self.btn_video)
        self.btn_video.style().polish(self.btn_video)
        self.update_status("视频检测结束", "normal")

    def on_camera_click(self):
        if self.camera_active:
            self.camera_active = False
            self.btn_camera.setText("  摄像头检测")
            self.btn_camera.setObjectName("btnSecondary")
            self.btn_camera.style().unpolish(self.btn_camera)
            self.btn_camera.style().polish(self.btn_camera)
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.update_status("无法打开摄像头", "error")
            return

        self.camera_active = True
        self.btn_camera.setText("  停止摄像头")
        self.btn_camera.setObjectName("btnPrimary")
        self.btn_camera.style().unpolish(self.btn_camera)
        self.btn_camera.style().polish(self.btn_camera)
        self.update_status("摄像头运行中...", "running")

        while self.camera_active:
            ret, frame = cap.read()
            if not ret:
                break

            result_img, count = self.detector.detect(frame)
            self.show_image(result_img)
            self.count_value.setText(str(count))

            QApplication.processEvents()
            time.sleep(0.03)

        cap.release()
        self.camera_active = False
        self.btn_camera.setText("  摄像头检测")
        self.btn_camera.setObjectName("btnSecondary")
        self.btn_camera.style().unpolish(self.btn_camera)
        self.btn_camera.style().polish(self.btn_camera)
        self.update_status("摄像头已停止", "normal")


def main():
    parser = argparse.ArgumentParser(description="轴承缺陷检测系统")
    parser.add_argument('--weights', type=str, default='runs/ablation/5_spnasnet_imse_imfocaleriou/weights/best.pt',
                        help='模型权重路径')
    parser.add_argument('--data', type=str, default='data.yaml', help='数据集配置文件路径')
    parser.add_argument('--conf', type=float, default=0.3, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.3, help='IoU阈值')
    args = parser.parse_args()

    data_cfg = load_data_config(args.data)
    class_names = data_cfg.get('names', ['object'])

    if not Path(args.weights).exists():
        print(f"错误: 未找到权重文件 {args.weights}")
        sys.exit(1)

    detector = Detector(
        weight_path=args.weights,
        class_names=class_names,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )

    app = QApplication(sys.argv)
    window = MainWindow(detector)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
