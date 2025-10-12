[TOC]

## 环境配置
#### conda
conda create -n yolov11 python=3.10
```.condarc
channels:
  - defaults
show_channel_urls: true
channel_alias: http://mirrors.tuna.tsinghua.edu.cn/anaconda
default_channels:
  - http://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - http://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
  - http://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
  - http://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/pro
  - http://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2
custom_channels:
  conda-forge: http://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  msys2: http://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  bioconda: http://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  menpo: http://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  pytorch: http://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  simpleitk: http://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
```
#### cuda
N卡？ -> cmd-`nvidia-smi` -> [CUDA Toolkit Archive | NVIDIA Developerhttps://developer.nvidia.com/cuda-toolkit-archive](https://developer.nvidia.com/cuda-toolkit-archive "CUDA Toolkit Archive | NVIDIA Developerhttps://developer.nvidia.com/cuda-toolkit-archive") -> cmd`nvcc -V` (cuda)
       -> [cudnn](https://developer.nvidia.com/rdp/cudnn-archive) for cuda -> unzip -> 全选复制进cuda文件夹替换，替换完即可
CPU? -> none

#### pytorch

N卡? -> `pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118`
CPU? -> `pip install torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --index-url https://download.pytorch.org/whl/cpu`
#### ultralytics
pip install ultralytics (`pip install ultralytics==8.3.20`)


#### YOLOv11
https://github.com/ultralytics/ultralytics/
建议v8.3.20
权重：常规使用yolov11n.pt即可

## 数据集
搜索引擎 + https://www.kaggle.com/ + https://universe.roboflow.com/ + 
## 手搓数据集
[文件夹示例图片](./attachments/folders.png)
`conda create -n labelimg python=3.8` -> `pip install labelimg` -> cd data -> `labelimg JPEGImages classes.txt` -> 
点击change save dir 切换到Annotations目录之中，点击save下面的图标切换到Pascal voc格式
切换好之后点击软件上边的view，将 Auto Save mode（切换到下一张图会自动保存标签）和Display Labels（显示标注框和标签） 保持打开状态
w + a + d + del 手标
转格式 + 划分数据集
## 模型训练
在yolov11根目录下（也就是本文推荐的ultralytics-8.3.20目录下）创建一个新的data.yaml文件，也可以是其他名字的例如hat.yaml文件，文件名可以变但是后缀需要为.yaml，内容如下，文件夹路径分别修改为前边划分后数据集的路径。test可有可无
```yaml
train: f:/VOCdevkit/train/images  # train images (relative to 'path') 128 images
val: f:/VOCdevkit/val/images  # val images (relative to 'path') 128 images
test: f:/VOCdevkit/test/images
 
nc: 2
 
# Classes
names: ['hat','nohat']
```
下载完成之后放入ultralytics-8.3.20根目录中，创建一个yolov11_train.py文件，内容如下，关闭amp训练
```python
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
if __name__ == '__main__':
  model = YOLO('ultralytics/cfg/models/11/yolo11n.yaml')
  model.load('yolo11n.pt')  #注释则不加载
  results = model.train(
    data='data.yaml',  #数据集配置文件的路径
    epochs=200,  #训练轮次总数
    batch=16,  #批量大小，即单次输入多少图片训练
    imgsz=640,  #训练图像尺寸
    workers=8,  #加载数据的工作线程数
    device= 0,  #指定训练的计算设备，无nvidia显卡则改为 'cpu'
    optimizer='SGD',  #训练使用优化器，可选 auto,SGD,Adam,AdamW 等
    amp= True,  #True 或者 False, 解释为：自动混合精度(AMP) 训练
    cache=False  # True 在内存中缓存数据集图像，服务器推荐开启
)
```
```bash
yolo task=detect mode=train model=yolo11n.yaml pretrained=yolo11n.pt data=data.yaml epochs=200 imgsz=640 device=0 optimizer='SGD' workers=8 batch=64 amp=False cache=False
```
## 一些脚本

VOC-xml，txt-YOLO
#### 将包含多边形标注的JSON文件转换为文本文件，以便于目标检测任务中使用矩形框形式的标注
```python
import os
import json
 
# 定义JSON文件夹路径和输出txt文件夹路径
json_folder = r'f:\111' #修改为json文件夹
output_txt_folder = r'f:\333' #修改为输出txt文件夹
 
# 类别列表
category_list = ["Tailings Ponds", "Bare Land", "Water Reservoir"] #这里需要修改列出所有标签
 
# 列出文件夹中的所有JSON文件
json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]
 
for json_file in json_files:
    with open(os.path.join(json_folder, json_file), 'r') as f:
        data = json.load(f)
 
    output_txt_path = os.path.join(output_txt_folder, json_file.replace('.json', '.txt'))
 
    with open(output_txt_path, 'w') as txt_file:
 
        for shape in data['shapes']:
            category = category_list.index(shape['label'])
            points = shape['points']
            x_values = [point[0] for point in points]
            y_values = [point[1] for point in points]
            x_min = min(x_values)
            x_max = max(x_values)
            y_min = min(y_values)
            y_max = max(y_values)
 
            x_center = max(0, (x_min + x_max) / 2.0 / data['imageWidth'])
            y_center = max(0, (y_min + y_max) / 2.0 / data['imageHeight'])
            width = max(0, (x_max - x_min) / data['imageWidth'])
            height = max(0, (y_max - y_min) / data['imageHeight'])
            txt_file.write(f"{category} {x_center} {y_center} {width} {height}\n")
 
    print(f"Saved normalized coordinates to: {output_txt_path}")
```

#### 数据集VOC格式转yolo格式
```python
import os
import xml.etree.ElementTree as ET
 

categories = ['hat','nohat'] # 【TODO】
category_to_index = {category: index for index, category in enumerate(categories)}
 
# 定义输入文件夹和输出文件夹
input_folder = r'f:\data\Annotations'  # 替换为实际的XML文件夹路径【TODO】
output_folder = r'f:\data\labels'  # 替换为实际的输出TXT文件夹路径 【TODO】
 
# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)
 
# 遍历输入文件夹中的所有XML文件
for filename in os.listdir(input_folder):
	if filename.endswith('.xml'):
		xml_path = os.path.join(input_folder, filename)
		# 解析XML文件
		tree = ET.parse(xml_path)
		root = tree.getroot()
		# 提取图像的尺寸
		size = root.find('size')
		width = int(size.find('width').text)
		height = int(size.find('height').text)
		# 存储name和对应的归一化坐标
		objects = []
 
		# 遍历XML中的object标签
		for obj in root.findall('object'):
			name = obj.find('name').text
			if name in category_to_index:
				category_index = category_to_index[name]
			else:
				continue  # 如果name不在指定类别中，跳过该object
 
			bndbox = obj.find('bndbox')
			xmin = int(bndbox.find('xmin').text)
			ymin = int(bndbox.find('ymin').text)
			xmax = int(bndbox.find('xmax').text)
			ymax = int(bndbox.find('ymax').text)
 
			# 转换为中心点坐标和宽高
			x_center = (xmin + xmax) / 2.0
			y_center = (ymin + ymax) / 2.0
			w = xmax - xmin
			h = ymax - ymin
 
			# 归一化
			x = x_center / width
			y = y_center / height
			w = w / width
			h = h / height
 
			objects.append(f"{category_index} {x} {y} {w} {h}")
 
		# 输出结果到对应的TXT文件
		txt_filename = os.path.splitext(filename)[0] + '.txt'
		txt_path = os.path.join(output_folder, txt_filename)
		with open(txt_path, 'w') as f:
			for obj in objects:
				f.write(obj + '\n')
```

#### 数据集划分为训练集、验证集和测试集
```python
import os
import shutil
import random
 
# random.seed(0)  #随机种子，可自选开启
def split_data(file_path, label_path, new_file_path, train_rate, val_rate, test_rate):
	images = os.listdir(file_path)
	labels = os.listdir(label_path)
	images_no_ext = {os.path.splitext(image)[0]: image for image in images}
	labels_no_ext = {os.path.splitext(label)[0]: label for label in labels}
	matched_data = [(img, images_no_ext[img], labels_no_ext[img]) for img in images_no_ext if img in labels_no_ext]
 
	unmatched_images = [img for img in images_no_ext if img not in labels_no_ext]
	unmatched_labels = [label for label in labels_no_ext if label not in images_no_ext]
	if unmatched_images:
		print("未匹配的图片文件:")
		for img in unmatched_images:
			print(images_no_ext[img])
	if unmatched_labels:
		print("未匹配的标签文件:")
		for label in unmatched_labels:
			print(labels_no_ext[label])
 
	random.shuffle(matched_data)
	total = len(matched_data)
	train_data = matched_data[:int(train_rate * total)]
	val_data = matched_data[int(train_rate * total):int((train_rate + val_rate) * total)]
	test_data = matched_data[int((train_rate + val_rate) * total):]
 
	# 处理训练集
	for img_name, img_file, label_file in train_data:
		old_img_path = os.path.join(file_path, img_file)
		old_label_path = os.path.join(label_path, label_file)
		new_img_dir = os.path.join(new_file_path, 'train', 'images')
		new_label_dir = os.path.join(new_file_path, 'train', 'labels')
		os.makedirs(new_img_dir, exist_ok=True)
		os.makedirs(new_label_dir, exist_ok=True)
		shutil.copy(old_img_path, os.path.join(new_img_dir, img_file))
		shutil.copy(old_label_path, os.path.join(new_label_dir, label_file))
	# 处理验证集
	for img_name, img_file, label_file in val_data:
		old_img_path = os.path.join(file_path, img_file)
		old_label_path = os.path.join(label_path, label_file)
		new_img_dir = os.path.join(new_file_path, 'val', 'images')
		new_label_dir = os.path.join(new_file_path, 'val', 'labels')
		os.makedirs(new_img_dir, exist_ok=True)
		os.makedirs(new_label_dir, exist_ok=True)
		shutil.copy(old_img_path, os.path.join(new_img_dir, img_file))
		shutil.copy(old_label_path, os.path.join(new_label_dir, label_file))
	# 处理测试集
	for img_name, img_file, label_file in test_data:
		old_img_path = os.path.join(file_path, img_file)
		old_label_path = os.path.join(label_path, label_file)
		new_img_dir = os.path.join(new_file_path, 'test', 'images')
		new_label_dir = os.path.join(new_file_path, 'test', 'labels')
		os.makedirs(new_img_dir, exist_ok=True)
		os.makedirs(new_label_dir, exist_ok=True)
		shutil.copy(old_img_path, os.path.join(new_img_dir, img_file))
		shutil.copy(old_label_path, os.path.join(new_label_dir, label_file))
	print("数据集已划分完成")
 
if __name__ == '__main__':
	file_path = r"f:\data\JPEGImages"  # 图片文件夹【TODO】
	label_path = r'f:\data\labels'  # 标签文件夹 【TODO】
	new_file_path = r"f:\VOCdevkit"  # 新数据存放位置 【TODO】
	split_data(file_path, label_path, new_file_path, train_rate=0.8, val_rate=0.1, test_rate=0.1)
```

#### 模型测试
```python
from ultralytics import YOLO
# 加载训练好的模型，改为自己的路径
model = YOLO('runs/detect/train/weights/best.pt')  #修改为训练好的路径
source = 'test1.jpg' #修改为自己的图片路径及文件名
# 运行推理，并附加参数
model.predict(source, save=True)
```
#### ui
```python
import cv2,sys
import numpy as np
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from PySide6.QtCore import *
from ultralytics import YOLO
from collections import Counter
 
class GradientWidget(QWidget):
	def paintEvent(self, event):
		painter = QPainter(self)
		gradient = QLinearGradient(0, 0, self.width(), self.height())
		gradient.setColorAt(0, QColor(240, 248, 255))
		gradient.setColorAt(1, QColor(230, 240, 250))
		painter.fillRect(self.rect(), gradient)
 
 
class MainWindow(QMainWindow):
	def __init__(self):
		super().__init__()
 
		self.xiaolian_ui()
		self.model = None
		self.result = None
		self.con = 0.25
 
	def xiaolian_ui(self):
		self.setFixedSize(1280, 590)
		self.setMinimumSize(1280, 590)
		self.setMaximumSize(1280, 590)
		self.setWindowTitle('@author：笑脸惹桃花')
		self.setWindowIcon(QIcon("icon.png"))
 
		# 主布局
		main_widget = GradientWidget()
		main_layout = QHBoxLayout(main_widget)
		main_layout.setContentsMargins(15, 15, 15, 15)
		main_layout.setSpacing(15)
 
		# ===== 左侧控制面板 =====
		left_panel = QWidget()
		left_panel.setMaximumWidth(220)
		left_layout = QVBoxLayout(left_panel)
		left_layout.setContentsMargins(5, 5, 5, 5)
		left_layout.setSpacing(8)
 
		# Logo
		logo = QLabel("""<div style='text-align: center; font-family: Arial; 
								font-size: 14pt; font-weight: bold; color: #2c3e50;'>
								YOLOv12 Detection</div>""")
		left_layout.addWidget(logo)
 
		# 操作按钮
		btn_group = QGroupBox("操作面板")
		btn_group.setStyleSheet("""
					QGroupBox {
						border: 1px solid #95a5a6;
						border-radius: 4px;
						margin-top: 6px;
					}
					QGroupBox::title {
						subcontrol-origin: margin;
						left: 6px;
						color: #34495e;
						font: bold 11px;
					}
				""")
		btn_layout = QVBoxLayout()
		buttons = [
			("加载模型", self.load_model),
			("图片检测", self.select_image),
			("停止", self.stop_detect)
		]
		for text, slot in buttons:
			btn = QPushButton(text)
			btn.setFixedHeight(32)
			btn.setStyleSheet(f"""
						QPushButton {{
							font: 12px 'Microsoft YaHei';
							background: '#f8f9fa' ;
							border: 1px solid #ced4da;
							border-radius: 3px;
							padding: 4px;
						}}
						QPushButton:hover {{ background: #e9ecef; }}
					""")
			btn.clicked.connect(slot)
			btn_layout.addWidget(btn)
		btn_group.setLayout(btn_layout)
		left_layout.addWidget(btn_group)
 
		# 修改状态指示部分为信息输出框
		status_group = QGroupBox("检测信息")
		status_group.setStyleSheet(
			"QGroupBox { border: 1px solid gray; border-radius: 5px; margin-top: 1ex; } QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 3px; }")
		status_layout = QVBoxLayout()
		self.output_text = QTextEdit(self)
		self.output_text.setReadOnly(True)
		status_layout.addWidget(self.output_text)
		status_group.setLayout(status_layout)
		left_layout.addWidget(status_group)
		left_layout.addStretch()
 
 
 
		# 退出按钮
		exit_btn = QPushButton("退出系统")
		exit_btn.setFixedHeight(30)
		exit_btn.setStyleSheet("""
					QPushButton {
						background: #e74c3c;
						color: white;
						font: bold 12px 'Microsoft YaHei';
						border-radius: 3px;
						padding: 4px;
					}
					QPushButton:hover { background: #c0392b; }
				""")
		exit_btn.clicked.connect(self.close)
		left_layout.addWidget(exit_btn)
 
		# ===== 右侧显示区域 =====
		right_panel = QWidget()
		right_layout = QHBoxLayout(right_panel)
		right_layout.setContentsMargins(0, 0, 0, 0)
		right_layout.setSpacing(12)
 
		def create_display(title):
			box = QWidget()
			box.setStyleSheet("""
						background: white;
						border: 1px solid #bdc3c7;
						border-radius: 5px;
					""")
			layout = QVBoxLayout(box)
			layout.setContentsMargins(0, 0, 0, 0)
 
			# 标题栏
			title_bar = QLabel(title)
			title_bar.setStyleSheet("""
						background: #f8f9fa;
						color: #2c3e50;
						font: bold 30px 'Microsoft YaHei';
						padding: 6px;
						border-bottom: 1px solid #ced4da;
					""")
			title_bar.setAlignment(Qt.AlignCenter)
			layout.addWidget(title_bar)
 
			# 图像显示
			img_label = QLabel()
			img_label.setAlignment(Qt.AlignCenter)
			img_label.setMinimumSize(500, 500)
			img_label.setMaximumSize(500, 500)
			img_label.setStyleSheet("background: #2c3e50;")
			layout.addWidget(img_label)
 
			return box, img_label
 
		self.cam_box, self.label1 = create_display("实时画面")
		self.result_box, self.label2 = create_display("检测结果")
		right_layout.addWidget(self.cam_box)
		right_layout.addWidget(self.result_box)
 
		main_layout.addWidget(left_panel)
		main_layout.addWidget(right_panel, 1)
		self.setCentralWidget(main_widget)
 
 
	def load_model(self):
		self.result = None
		model_path, _ = QFileDialog.getOpenFileName(self, "选择模型文件", filter='*.pt')
		if model_path:
			self.model = YOLO(model_path)
 
	def select_image(self):
		self.result = None
		image_path, fileType = QFileDialog.getOpenFileName(self, "选择图片文件", filter='*.jpg *.png *.bmp')
		if image_path:
			img = cv2.imread(image_path)
			self.detect_image(img)
 
 
	def stop_detect(self):
		self.result = None
		img = cv2.cvtColor(np.zeros((580, 550), np.uint8), cv2.COLOR_BGR2RGB)
		img = QImage(img.data, img.shape[1], img.shape[0], QImage.Format_RGB888)
		self.label1.setPixmap(QPixmap.fromImage(img))
		self.label2.setPixmap(QPixmap.fromImage(img))
		self.display_statistics()
 
 
	def close(self):
		exit()
 
	def detect_image(self, img):
		if self.model is not None:
			frame = img
			results = self.model.predict(frame,conf=self.con)
			image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			height1, width1, channel1 = frame.shape
			bytesPerLine1 = 3 * width1
			qimage1 = QImage(image_rgb.data, width1, height1, bytesPerLine1, QImage.Format_RGB888)
			pixmap1 = QPixmap.fromImage(qimage1)
			self.label1.setPixmap(pixmap1.scaled(self.label1.size(), Qt.AspectRatioMode.IgnoreAspectRatio))
			annotated_image = results[0].plot()
			annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)  # 转换为 RGB
			height2, width2, channel2 = annotated_image.shape
			bytesPerLine2 = 3 * width2
			qimage2 = QImage(annotated_image.data, width2, height2, bytesPerLine2, QImage.Format_RGB888)
			pixmap2 = QPixmap.fromImage(qimage2)
			pixmap2 = pixmap2.scaled(self.label2.size(), Qt.AspectRatioMode.IgnoreAspectRatio)
			self.result = results
			self.label2.setPixmap(pixmap2)
			self.display_statistics()
 
	def stat(self):
		detected_classes = []
		target_range = {0, 1}  #修改为自己的类别
		if self.result == None:
			return None
		for r in self.result:
			classes = r.boxes.cls.cpu().numpy().astype(int).tolist()
			# 筛选出在目标范围内的类别，并去重
			detected_classes.extend([cls for cls in classes if cls in target_range])
		class_counts = Counter(detected_classes)
		class_counts_dic = dict(class_counts)
		return class_counts_dic
 
	def display_statistics(self):
		class_counts = self.stat()
		if class_counts == None:
			self.output_text.setText('')
			return
		#修改class_labels为自己的类别对应关系，可中文
		class_labels = {
			0: "helmet", 1: "vest"
		}
		# 构建输出字符串
		output_string = ""
		for class_id, count in class_counts.items():
			label = class_labels.get(class_id, f"类别{class_id}")  # 如果没有找到标签，则使用默认标签
			output_string += f"{label}: {count} 个\n"
 
		self.output_text.setText(output_string)
 
 
	def closeEvent(self, event: QEvent):
		event.accept()
 
if __name__ == '__main__':
	app = QApplication(sys.argv)
	window = MainWindow()
	window.show()
	sys.exit(app.exec())
```
