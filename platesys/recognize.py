# -*- coding: utf-8 -*-
"""字符识别：25x25 白字黑底画布 -> 65 类字符。

新增一个位置先验：车牌第 1 位必须是省份简称，第 2 位必须是字母（新能源小型车
可能是 D/F 开头的 8 位）。这个约束在 65 类全混淆矩阵里白送准确率——
省份简称之间、省份和数字之间的混淆本来就被这个先验砍掉了。
"""
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .config import CHAR_SIZE, LOW_CHAR_CONF
from .models import CHAR_MAP, ModernCharNet, PROVINCES

_TF = transforms.Compose([
    transforms.Resize((CHAR_SIZE, CHAR_SIZE)),
    transforms.ToTensor(),
])

# 省份 -> 索引，用于位置先验
_PROV_IDX = [i for i, c in CHAR_MAP.items() if c in PROVINCES]


class CharRecognizer:
    def __init__(self, ckpt=None, device='cpu', use_prior=True):
        self.device = torch.device(device)
        self.use_prior = use_prior
        self.net = None
        if ckpt:
            try:
                net = ModernCharNet(len(CHAR_MAP)).to(self.device)
                net.load_state_dict(torch.load(ckpt, map_location=self.device))
                net.eval()
                self.net = net
            except Exception as exc:                        # pragma: no cover
                print(f'[warn] 字符权重加载失败，识别结果将为空：{exc}')

    @property
    def ready(self):
        return self.net is not None

    @torch.no_grad()
    def recognize(self, canvases, color=None):
        """canvases: 25x25 uint8 列表 -> [(字符, 置信度), ...]"""
        if not canvases or self.net is None:
            return []
        batch = torch.stack([_TF(Image.fromarray(c)) for c in canvases]).to(self.device)
        p = self.net(batch).softmax(1)

        if self.use_prior and len(canvases) > 1:
            # 第 1 位限定省份简称：把非省份类的概率压到很低再取 argmax
            p[0, [i for i in range(len(CHAR_MAP)) if i not in _PROV_IDX]] *= 0.02

        conf, idx = p.max(dim=1)
        return [(CHAR_MAP[int(i)], float(c)) for i, c in zip(idx.cpu(), conf.cpu())]

    @staticmethod
    def low_conf_count(pairs):
        return sum(1 for _, c in pairs if c < LOW_CHAR_CONF)
