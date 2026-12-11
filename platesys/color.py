# -*- coding: utf-8 -*-
"""车牌底色分类：CNN 为主，HSV 色彩占比作兜底/交叉校验。

底色不是并行输出的一个附加标签，它决定后面两件事：
    1. 字符极性 —— 蓝牌白字，绿牌/黄牌黑字
    2. 字符位数 —— 绿牌 8 位，蓝黄 7 位
所以底色错了，后面全错。这里给两层保险：CNN 概率 + HSV 占比。
"""
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .config import COLOR_CLASSES, COLOR_H, COLOR_W
from .detect import HSV_RANGES
from .models import PlateColorNet

_TF = transforms.Compose([
    transforms.Resize((COLOR_H, COLOR_W)),
    transforms.ToTensor(),          # 只到 0~1，标准化在 PlateColorNet 内部完成
])


def hsv_ratios(bgr):
    """三个底色在牌面像素中的占比，用来兜底和交叉校验。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])
    out = {}
    for name, (lo, hi) in HSV_RANGES.items():
        m = cv2.inRange(hsv, np.array(lo), np.array(hi))
        out[name] = float((m > 0).sum()) / max(1.0, total)
    return out


def hsv_predict(bgr):
    """纯规则兜底：占比最大的底色。返回 (name, conf, probs)。"""
    r = hsv_ratios(bgr)
    s = sum(r.values())
    if s < 1e-6:
        return 'blue', 0.34, {k: round(1 / 3, 4) for k in COLOR_CLASSES}
    probs = {k: round(v / s, 4) for k, v in r.items()}
    name = max(probs, key=probs.get)
    return name, float(probs[name]), probs


class ColorClassifier:
    """CNN 底色分类器。权重缺失时自动退化为 HSV 规则，保证流程能跑。"""

    def __init__(self, ckpt=None, device='cpu'):
        self.net = None
        self.device = torch.device(device)
        if ckpt:
            try:
                net = PlateColorNet(len(COLOR_CLASSES)).to(self.device)
                net.load_state_dict(torch.load(ckpt, map_location=self.device))
                net.eval()
                self.net = net
            except Exception as exc:                       # pragma: no cover
                print(f'[warn] 底色权重加载失败，退化为 HSV 规则：{exc}')

    @property
    def ready(self):
        return self.net is not None

    @torch.no_grad()
    def predict(self, crop_bgr):
        """返回 (底色, 置信度, 三类概率dict)。"""
        if crop_bgr is None or crop_bgr.size == 0:
            return 'blue', 0.0, {k: 0.0 for k in COLOR_CLASSES}
        if self.net is None:
            return hsv_predict(crop_bgr)

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = _TF(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        p = self.net(x).softmax(1)[0].cpu()
        idx = int(p.argmax())
        return COLOR_CLASSES[idx], float(p[idx]), {
            COLOR_CLASSES[i]: round(float(p[i]), 4) for i in range(len(COLOR_CLASSES))}
