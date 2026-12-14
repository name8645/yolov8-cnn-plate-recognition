# -*- coding: utf-8 -*-
"""全项目唯一配置源。

以前三套代码各写各的路径（src/ 用 BASE_DIR、plate_system 用 REPO、tools 里再算一遍），
任何一次挪目录都会漏改。现在所有路径、超参、业务语义、阈值都只在这里定义一次，
其余模块一律 `from .config import XXX`。

环境变量可覆盖关键位置（便于换机器 / 换数据盘）：
    PLATESYS_DATA     数据根目录
    PLATESYS_WEIGHTS  权重目录
    PLATESYS_RUNS     训练与评估产物目录
    PLATESYS_DET_DATA 检测合成数据集目录（必须是纯 ASCII 路径，见下）
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(name, default):
    v = os.environ.get(name)
    return os.path.abspath(v) if v else default


# ==================== 目录 ====================
DATA = _env('PLATESYS_DATA', os.path.join(ROOT, 'data'))
WEIGHTS = _env('PLATESYS_WEIGHTS', os.path.join(ROOT, 'weights'))
RUNS = _env('PLATESYS_RUNS', os.path.join(ROOT, 'runs'))

# 数据子目录
CHAR_DATA = os.path.join(DATA, 'character')          # 16222 张 20x20 单字符，65 类
COLOR_DATA = os.path.join(DATA, 'plates_color')      # 300 张整牌裁剪图，3 类底色
SCENES = os.path.join(DATA, 'scenes')                # 真实整车场景图
PLATES_EXT = os.path.join(DATA, 'plates_ext')        # 外部来源整牌裁剪图（13 张）
DEMO_DIR = os.path.join(DATA, 'demo')                # 演示图
MANIFESTS = os.path.join(DATA, 'manifests')

# 检测合成数据集：**必须放在纯 ASCII 路径**。
# 仓库路径本身含中文（车牌识别CarPlateRecognizition-streamlit），ultralytics 内部用
# cv2.imread 读图，遇到中文路径会静默返回 None，训练直接崩在 0 张图。
# 所以默认放到仓库的兄弟目录，而不是仓库里面。
DETECT_DATA = _env('PLATESYS_DET_DATA',
                   os.path.join(os.path.dirname(ROOT), 'platesys_detect_synth'))

# 权重
COLOR_CKPT = os.path.join(WEIGHTS, 'color_net.pth')
CHAR_CKPT = os.path.join(WEIGHTS, 'char_net.pth')
DETECT_CKPT = os.path.join(WEIGHTS, 'plate_det.pt')
DETECT_BASE = os.path.join(WEIGHTS, 'yolov8n.pt')    # 预训练骨干，离线时自动下载

# 演示图
DEMO_IMAGE = os.path.join(DEMO_DIR, 'Car.jpg')

# ==================== 底色语义 ====================
COLOR_CLASSES = ['blue', 'green', 'yellow']

COLOR_DESC = {
    'blue': '蓝牌·普通小型汽车',
    'green': '绿牌·新能源',
    'yellow': '黄牌·大型汽车/教练车',
}

# 底色 -> 字符位数。绿牌 8 位，蓝黄 7 位。
# 这不只是输出文案：它是分割器的收敛目标，也是结果可信度的一部分。
EXPECTED_LEN = {'blue': 7, 'green': 8, 'yellow': 7}

# 底色 -> 字符极性（True 表示深色字浅色底）
DARK_CHARS = {'blue': False, 'green': True, 'yellow': True}

# ==================== 模型输入 ====================
COLOR_H, COLOR_W = 80, 240      # 底色分类输入
COLOR_MEAN = (0.485, 0.456, 0.406)
COLOR_STD = (0.229, 0.224, 0.225)
CHAR_SIZE = 20                  # 字符模型输入 20x20
CHAR_CANVAS = 25                # 切出的字符先居中到 25x25 再缩放
CHAR_CLASSES = 65

# ==================== 训练超参 ====================
COLOR_EPOCHS, COLOR_BATCH, COLOR_LR = 40, 32, 3e-3
CHAR_EPOCHS, CHAR_BATCH, CHAR_LR = 25, 256, 1e-3
DETECT_EPOCHS, DETECT_BATCH, DETECT_IMGSZ = 30, 16, 640
# 骨干来源：优先用 weights/yolov8n.pt（有就自动用），没有则用 yolov8n.yaml 从头训练。
# 本机网络访问不了 GitHub release 资源，所以默认走 yaml 从头训；
# 能联网的机器把 yolov8n.pt 丢进 weights/ 即可自动切回微调。
DETECT_MODEL = os.environ.get('PLATESYS_DET_MODEL', 'yolov8n.yaml')
DETECT_SYNTH_TRAIN = 1600       # 合成训练图数量
DETECT_SYNTH_VAL = 240          # 合成验证图数量

# ==================== 推理阈值 ====================
DETECT_CONF = 0.25              # YOLO 输出置信度下限
DETECT_IOU = 0.45               # YOLO NMS IoU
DETECT_MAX = 5                  # 最多保留候选数
RERANK_TOP = 3                  # 参与端到端重排序的候选数
LOW_COLOR_CONF = 0.60           # 底色置信度低于此值给出告警
LOW_CHAR_CONF = 0.50            # 单字置信度低于此值计入告警

# 只保留面积不小于整图该比例的候选，避免把远处小噪点当车牌
MIN_AREA_RATIO = 0.0025
# 候选框宽高比合理区间（中国车牌 440:140 ≈ 3.14，绿牌 480:140 ≈ 3.43）
ASPECT_RANGE = (1.8, 6.5)

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def ensure_dirs():
    for d in (WEIGHTS, RUNS):
        os.makedirs(d, exist_ok=True)


def as_dict():
    """给 `cli.py info` 用：打印当前生效的配置。"""
    keys = ['ROOT', 'DATA', 'WEIGHTS', 'RUNS', 'CHAR_DATA', 'COLOR_DATA', 'SCENES',
            'PLATES_EXT', 'DETECT_DATA', 'COLOR_CKPT', 'CHAR_CKPT', 'DETECT_CKPT',
            'DETECT_MODEL', 'DETECT_EPOCHS', 'DETECT_IMGSZ', 'DETECT_CONF']
    return {k: globals()[k] for k in keys}
