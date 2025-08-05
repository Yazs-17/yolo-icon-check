import os
import sys, cv2, numpy as np
from collections import Counter
from ultralytics import YOLO
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QIcon, QPixmap, QImage, QColor, QPainter, QLinearGradient
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QTextEdit,
    QFileDialog, QHBoxLayout, QVBoxLayout, QSplitter, QMessageBox, QSlider
)

__all__ = ["DetectionWindow"]

# ---------------------- 辅助线程 ---------------------- #
class VideoWorker(QThread):
    frame_ready = Signal(object, object, object)  # raw, annotated, results

    def __init__(self, yolo: YOLO, conf: float = 0.3, cam_id: int = 0):
        super().__init__()
        self.yolo, self.conf, self.cam_id = yolo, conf, cam_id
        self._alive = True

    def run(self):
        cap = cv2.VideoCapture(self.cam_id, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return
        while self._alive:
            ok, frame = cap.read()
            if not ok:
                break
            results = self.yolo.predict(frame, conf=self.conf)
            annotated = results[0].plot()
            self.frame_ready.emit(frame, annotated, results)
            if cv2.waitKey(1) == 27:
                break
        cap.release()

    def stop(self):
        self._alive = False
        self.wait()

# ---------------------- 渐变背景 ---------------------- #
class BackgroundWidget(QWidget):
    def paintEvent(self, e):
        p = QPainter(self)
        g = QLinearGradient(0, 0, 0, self.height())
        g.setColorAt(0, QColor("#e8f5e9"))  # 绿白渐变
        g.setColorAt(1, QColor("#ffffff"))
        p.fillRect(self.rect(), g)

# ---------------------- 主界面 ---------------------- #
class DetectionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO 实时检测")
        self.setWindowIcon(QIcon("icon.png"))
        self.setFixedSize(1280, 720)
        self._model = None
        self._worker: VideoWorker | None = None
        self._latest_result = None
        self.conf_val = 30  # 对应 0.30
        self._setup_ui()
        self._apply_style()

    # ---------------- UI 构造 ---------------- #
    def _setup_ui(self):
        central = BackgroundWidget()
        wrapper = QVBoxLayout(central); wrapper.setContentsMargins(10, 10, 10, 10)

        # 顶部按钮区
        btn_row = QHBoxLayout(); btn_row.setSpacing(10)
        self.btn_load = QPushButton("载入权重")
        self.btn_img = QPushButton("图片预测")
        self.btn_cam = QPushButton("开启摄像头")
        self.btn_stop = QPushButton("停止")
        self.btn_exit = QPushButton("退出")
        btn_widgets = [self.btn_load, self.btn_img, self.btn_cam, self.btn_stop, self.btn_exit]
        for b in btn_widgets:
            b.setCursor(Qt.PointingHandCursor)
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        wrapper.addLayout(btn_row)

        # 置信度滑块
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("阈值:"))
        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(10, 75); self.slider.setValue(self.conf_val)
        conf_layout.addWidget(self.slider)
        self.lbl_conf = QLabel(f"{self.conf_val/100:.2f}")
        conf_layout.addWidget(self.lbl_conf)
        conf_layout.addStretch(1)
        wrapper.addLayout(conf_layout)

        # 中部显示区
        splitter = QSplitter(Qt.Horizontal)
        self.view_raw = QLabel("原始画面"); self._init_view(self.view_raw)
        self.view_pred = QLabel("预测结果"); self._init_view(self.view_pred)
        splitter.addWidget(self.view_raw); splitter.addWidget(self.view_pred)
        wrapper.addWidget(splitter, stretch=1)

        # 信息输出
        self.txt_info = QTextEdit(); self.txt_info.setReadOnly(True)
        wrapper.addWidget(self.txt_info, stretch=0)

        self.setCentralWidget(central)

        # 连接信号
        self.btn_load.clicked.connect(self._load_weights)
        self.btn_img.clicked.connect(self._select_image)
        self.btn_cam.clicked.connect(self._start_camera)
        self.btn_stop.clicked.connect(self._stop_all)
        self.btn_exit.clicked.connect(self.close)
        self.slider.valueChanged.connect(self._update_conf)

    def _apply_style(self):
        self.setStyleSheet("""
            QPushButton{background:#ffffff;border:1px solid #90a4ae;border-radius:4px;padding:6px 12px;font:14px '微软雅黑';}
            QPushButton:hover{background:#c8e6c9;}
            QLabel{color:#37474f;}
            QTextEdit{background:#f5f5f5;border:1px solid #cfd8dc;border-radius:4px;}
        """)

    # ---------------- 事件回调 ---------------- #
    # def _load_weights(self):
    #     p,_ = QFileDialog.getOpenFileName(self, "选择 pt 模型", filter="*.pt")
    #     if p:
    #         self._model = YOLO(p)
    #         QMessageBox.information(self, "模型加载", "权重加载成功！")
    def _load_weights(self):
        fixed_path = "model/best.pt"
        if os.path.exists(fixed_path):
            self._model = YOLO(fixed_path)
            QMessageBox.information(self, "模型加载", "权重加载成功！")
        else:
            QMessageBox.warning(self, "错误", f"模型文件未找到: {fixed_path}")

    def _select_image(self):
        if not self._ensure_model():
            return
        path,_ = QFileDialog.getOpenFileName(self, "选择图片", filter="*.jpg *.png *.bmp")
        if path:
            img = cv2.imread(path)
            self._predict_and_show(img)

    def _start_camera(self):
        if self._worker and self._worker.isRunning():
            return  # 已在运行
        if not self._ensure_model():
            return
        self._worker = VideoWorker(self._model, conf=self.slider.value()/100)
        self._worker.frame_ready.connect(self._update_views)
        self._worker.start()

    def _stop_all(self):
        if self._worker and self._worker.isRunning():
            self._worker.stop()
        self.view_raw.clear(); self.view_pred.clear(); self.txt_info.clear()

    def _update_conf(self, val:int):
        self.conf_val = val; self.lbl_conf.setText(f"{val/100:.2f}")
        if self._worker and self._worker.isRunning():
            self._worker.conf = val/100

    # ---------------- 内部逻辑 ---------------- #
    def _ensure_model(self):
        if not self._model:
            QMessageBox.warning(self, "提示", "请先载入权重文件")
            return False
        return True

    def _init_view(self, label: QLabel):
        label.setAlignment(Qt.AlignCenter)
        label.setMinimumSize(600, 600)
        label.setStyleSheet("background:#263238;color:#eceff1;font:16px '微软雅黑';border-radius:6px;")

    def _predict_and_show(self, img):
        res = self._model.predict(img, conf=self.slider.value()/100)
        annotated = res[0].plot()
        self._update_views(img, annotated, res)

    def _update_views(self, raw, annotated, res):
        self.view_raw.setPixmap(self._to_pixmap(raw))
        self.view_pred.setPixmap(self._to_pixmap(annotated))
        self._latest_result = res
        self._update_info()

    @staticmethod
    def _to_pixmap(mat):
        rgb = cv2.cvtColor(mat, cv2.COLOR_BGR2RGB)
        h,w,_ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg).scaled(600, 600, Qt.KeepAspectRatio)

    def _update_info(self):
        if not self._latest_result:
            self.txt_info.clear(); return
        res = self._latest_result[0]
        ids = res.boxes.cls.cpu().numpy().astype(int)
        counts = Counter(ids)
        text = "\n".join([f"{cls_id}: {cnt}" for cls_id, cnt in counts.items()])
        self.txt_info.setText(text)

    # ---------------- 关闭事件 ---------------- #
    def closeEvent(self, e):
        self._stop_all()
        e.accept()

# ---------------------- 运行入口 ---------------------- #
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = DetectionWindow()
    win.show()
    sys.exit(app.exec())