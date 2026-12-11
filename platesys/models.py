# -*- coding: utf-8 -*-
"""两个 CNN 的定义 + 字符表。

    PlateColorNet  3x80x240 彩色整牌图 -> 3 类底色
    ModernCharNet  1x20x20 灰度字符图   -> 65 类字符

与旧代码（src/main.py、legacy/plate_system/nets.py）的结构完全兼容，
旧权重可以直接 load 进新类，方便灰度替换。
"""
import torch
import torch.nn as nn


# ==================== 底色分类 ====================
class LumNorm(nn.Module):
    """逐图亮度归一化：x / mean(x)，三通道同除一个标量，色相与饱和度不变。

    ⚠️ 必须在 0~1 的原始尺度上做，**不能**放在标准化之后。
    标准化后的通道值有正有负，三通道均值可能接近 0 甚至为负，一除就把符号翻掉，
    蓝牌的 B 通道变负、G/R 变正，颜色关系彻底错乱（实测会把一部分蓝牌稳定判成绿牌）。
    """

    def forward(self, x):
        m = x.mean(dim=1, keepdim=True).clamp(min=1e-4)
        return x / m


class PlateColorNet(nn.Module):
    """输入 0~1 的 RGB 张量：LumNorm -> 标准化 -> 5 个 stride-2 卷积块 -> GAP -> FC。"""

    def __init__(self, num_classes=3, lum_norm=True,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.norm = LumNorm() if lum_norm else nn.Identity()
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 192), block(192, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.norm(x)
        x = (x - self.mean) / self.std
        return self.classifier(self.pool(self.features(x)).flatten(1))


# ==================== 字符识别 ====================
class ModernCharNet(nn.Module):
    """输入 (B,1,20,20)，输出 (B,65)。三层卷积 + BN + ReLU + Dropout。"""

    def __init__(self, num_classes=65):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


# 索引 -> 字符。顺序必须与 ImageFolder 对 data/character 的排序一致：
# 数字 0-9 -> 字母 A-Z（无 I/O）-> 31 个省份简称文件夹（按拼音名排序）。
CHAR_MAP = {
    0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
    10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'J',
    19: 'K', 20: 'L', 21: 'M', 22: 'N', 23: 'P', 24: 'Q', 25: 'R', 26: 'S', 27: 'T',
    28: 'U', 29: 'V', 30: 'W', 31: 'X', 32: 'Y', 33: 'Z',
    34: '川', 35: '鄂', 36: '赣', 37: '甘', 38: '贵', 39: '桂',
    40: '黑', 41: '沪', 42: '冀', 43: '津', 44: '京', 45: '吉', 46: '辽', 47: '鲁',
    48: '蒙', 49: '闽', 50: '宁', 51: '青', 52: '琼', 53: '陕', 54: '苏', 55: '晋',
    56: '皖', 57: '湘', 58: '新', 59: '豫', 60: '渝', 61: '粤', 62: '云', 63: '藏', 64: '浙',
}

# 省份简称集合：车牌第 1 位只能是这些，用来做位置先验
PROVINCES = set(CHAR_MAP[i] for i in range(34, 65))


def load_color_net(ckpt, device):
    net = PlateColorNet(len(['blue', 'green', 'yellow'])).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    return net


def load_char_net(ckpt, device):
    net = ModernCharNet(len(CHAR_MAP)).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    return net
