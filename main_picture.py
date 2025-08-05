import os
import sys


def _update_info(self):
    if not self._latest_result:
        self.txt_info.clear()
        return
    res = self._latest_result[0]
    ids = res.boxes.cls.cpu().numpy().astype(int)
    counts = Counter(ids)
    text = "\n".join([f"{self._model.names[cls_id]} ({cls_id}): {cnt}" for cls_id, cnt in counts.items()])
    self.txt_info.setText(text)
# 设置输出编码为 UTF-8
if sys.getdefaultencoding() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# 检测是否安装了 YOLO
try:
    from ultralytics import YOLO
except ImportError:
    print("请先安装 YOLOv8 库：pip install ultralytics")
    exit(1)

# 加载模型
model_path = "model/best.pt"
if not os.path.exists(model_path):
    print(f"模型文件未找到: {model_path}")
    exit(1)

model = YOLO(model_path)

# 遍历 images 文件夹中的图片并进行预测
images_dir = "images"
if not os.path.exists(images_dir):
    print(f"图片文件夹未找到: {images_dir}")
    exit(1)

for image_name in os.listdir(images_dir):
    image_path = os.path.join(images_dir, image_name)
    if os.path.isfile(image_path) and image_name.lower().endswith(('.jpg', '.png', '.bmp')):
        print(f"开始预测图片: {image_name}")
        results = model.predict(source=image_path)
        print(f"预测完成: {results}")
        # print(f)