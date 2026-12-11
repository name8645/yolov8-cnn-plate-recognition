# -*- coding: utf-8 -*-
"""路径与超参数配置。

数据仍复用仓库里已有的两套（不复制，避免几万张图翻倍占空间）：
    ../data/plates_color       300 张整牌裁剪图，3 类底色
    ../data/character           16222 张 20x20 单字符图，65 类

本文件夹只放代码、权重、脚本，训练产物统一写到 weights/。
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)

# ---------------- 数据 ----------------
COLOR_DATA = os.path.join(REPO, 'data', 'plates_color')
CHAR_DATA = os.path.join(REPO, 'data', 'character')

# ---------------- 产物 ----------------
WEIGHTS = os.path.join(ROOT, 'weights')
COLOR_CKPT = os.path.join(WEIGHTS, 'color_net.pth')
CHAR_CKPT = os.path.join(WEIGHTS, 'char_net.pth')
OUT_DIR = os.path.join(ROOT, 'out')

# ---------------- 模型 ----------------
COLOR_CLASSES = ['blue', 'green', 'yellow']
COLOR_MEAN = [0.485, 0.456, 0.406]
COLOR_STD = [0.229, 0.224, 0.225]
COLOR_H, COLOR_W = 80, 240          # 车牌裁剪图统一尺寸
CHAR_SIZE = 20                      # 字符模型输入 20x20
CHAR_CANVAS = 25                    # 分割出的字符先居中到 25x25，再缩放

# ---------------- 训练 ----------------
COLOR_EPOCHS = 40
COLOR_BATCH = 32
COLOR_LR = 3e-3
CHAR_EPOCHS = 10
CHAR_BATCH = 256
CHAR_LR = 1e-3

# ---------------- 业务语义 ----------------
# 底色 -> 中文说明（用于最终输出的"车牌类型"）
COLOR_DESC = {
    'blue': '蓝牌·普通小型汽车',
    'green': '绿牌·新能源',
    'yellow': '黄牌·大型汽车/教练车',
}
# 底色 -> 字符位数。绿牌是 8 位，其余 7 位。融合的核心价值之一：
# 底色给了长度先验，可以反过来校验分割结果对不对。
EXPECTED_LEN = {'blue': 7, 'green': 8, 'yellow': 7}
