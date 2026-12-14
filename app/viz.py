# -*- coding: utf-8 -*-
"""可视化：把 platesys 的识别结果画成前端能直接显示的 RGB 图。

一个必须处理的坑：**车牌号含中文省份简称**，`cv2.putText` 画不出中文，
会输出成 "???"。所以标注文字统一走 PIL + 系统中文字体，字体找不到时才降级
为 ASCII 文本（只保留字母数字）。
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Windows / macOS / Linux 上常见的中文字体，按优先级找
_FONT_CANDIDATES = (
    r'C:\Windows\Fonts\msyh.ttc',
    r'C:\Windows\Fonts\msyhbd.ttc',
    r'C:\Windows\Fonts\simhei.ttf',
    r'C:\Windows\Fonts\Deng.ttf',
    '/System/Library/Fonts/PingFang.ttc',
    '/System/Library/Fonts/STHeiti Medium.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
)

_FONT_CACHE = {}

# 底色 -> 页面展示用的中文名
COLOR_LABEL = {'blue': '蓝牌', 'green': '绿牌', 'yellow': '黄牌'}


def _font(size):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
    _FONT_CACHE[size] = font          # None 表示没找到，调用方降级
    return font


def _ascii_only(text):
    return ''.join(ch for ch in text if ord(ch) < 128) or '?'


# ==================== 标注框 ====================
def draw_result(bgr, res, box_color=(0, 200, 0)):
    """在原图上画定位框 + 车牌号标签。返回 RGB ndarray。

    没有定位到车牌时原样返回（转成 RGB），不抛异常。
    """
    if bgr is None:
        return None
    vis = bgr.copy()
    if res is not None and res.box:
        x1, y1, x2, y2 = res.box
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)

    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    if res is None or not res.box:
        return rgb

    label = res.plate_no or '未识别'
    h = max(1, rgb.shape[0])
    size = int(max(14, min(40, h * 0.045)))
    font = _font(size)

    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    if font is not None:
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x1, y1 = res.box[0], res.box[1]
        tx = max(0, min(x1, rgb.shape[1] - tw - 6))
        ty = y1 - th - 10
        if ty < 0:                     # 框贴顶时标签放到框内
            ty = min(rgb.shape[0] - th - 6, y1 + 4)
        draw.rectangle([tx - 3, ty - 3, tx + tw + 3, ty + th + 5], fill=box_color)
        draw.text((tx, ty), label, font=font, fill=(255, 255, 255))
    else:
        # 没中文字体：退回 cv2，只能画 ASCII
        x1, y1 = res.box[0], res.box[1]
        cv2.putText(rgb, _ascii_only(label), (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)
        return rgb
    return np.asarray(pil)


# ==================== 矫正后的牌面 / 字符条 ====================
def plate_crop(res):
    """透视矫正后的牌面图（RGB）。没有调试信息时返回 None。"""
    best = getattr(res, '_debug', None)
    if best is None or best.get('crop') is None:
        return None
    return cv2.cvtColor(best['crop'], cv2.COLOR_BGR2RGB)


def char_strip(res, cell=56):
    """切分出的单字条（RGB）。用于直观检查分割是否切对。"""
    best = getattr(res, '_debug', None)
    if best is None:
        return None
    canv = best.get('canvases') or []
    if not canv:
        return None
    cells = [cv2.cvtColor(cv2.resize(c, (cell, cell),
                                     interpolation=cv2.INTER_NEAREST),
                          cv2.COLOR_GRAY2BGR) for c in canv]
    strip = np.hstack(cells)
    return cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)


def char_gray_cells(res, cell=72):
    """逐字灰度格列表，配合逐字置信度一起展示。"""
    best = getattr(res, '_debug', None)
    if best is None:
        return []
    out = []
    for c in (best.get('canvases') or []):
        g = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_NEAREST)
        out.append(g)
    return out


# ==================== 底色概率 ====================
def color_prob_items(res):
    """底色概率 -> [(中文名, 概率)]，按概率降序。"""
    if not res or not res.color_probs:
        return []
    items = [(COLOR_LABEL.get(k, k), float(v)) for k, v in res.color_probs.items()]
    return sorted(items, key=lambda kv: kv[1], reverse=True)
