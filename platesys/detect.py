# -*- coding: utf-8 -*-
"""车牌检测：YOLO 为主，HSV 颜色掩码兜底，两者取并集后去重。

为什么要两套：
    * YOLO 学的是"车牌长什么样"，能扛反光、倾斜、夜间、带标注框、多车场景；
      但它是数据驱动的，遇到训练分布外的构图（比如整张图就是一块车牌）可能漏检。
    * HSV 只认"蓝/绿/黄的大色块"，对裁剪好的整牌图几乎不会漏，
      但对整车图容易被车身颜色、反光、车牌外的蓝衣服骗走。

旧流程（legacy/getplate.py 的 find_card）只用第二种，且写死蓝色，所以：
    - 绿牌、黄牌根本定位不到；
    - 真实整车图上被车身/天空带偏（实测 ccpd_000 蓝牌被判成绿牌、只切出 4 个字符）。

这里把两者都当"提案器"，谁对谁错交给后面的底色 CNN 和端到端质量分去裁决。
"""
import os

import cv2
import numpy as np

from .config import (ASPECT_RANGE, DETECT_CONF, DETECT_IOU, DETECT_MAX,
                     MIN_AREA_RATIO)

# HSV 区间与构建数据集时的判定区间一致（OpenCV H: 0-179）
HSV_RANGES = {
    'blue': ((100, 80, 60), (140, 255, 255)),
    'green': ((55, 60, 60), (99, 255, 255)),
    'yellow': ((13, 80, 80), (32, 255, 255)),
}


class Detection:
    """一个车牌候选。

    box   : 轴对齐框 (x1, y1, x2, y2)，用于展示与兜底裁剪
    quad  : 四角点 (4,2) float32，顺时针；有倾斜时用它做透视矫正
    score : 0~1，YOLO 置信度或 HSV 候选的启发式得分
    source: 'yolo' | 'hsv'
    """

    __slots__ = ('box', 'quad', 'score', 'source')

    def __init__(self, box, quad=None, score=0.5, source='hsv'):
        self.box = tuple(int(v) for v in box)
        self.quad = quad
        self.score = float(score)
        self.source = source

    @property
    def area(self):
        x1, y1, x2, y2 = self.box
        return max(1, (x2 - x1) * (y2 - y1))

    def __repr__(self):
        return f'<Detection {self.source} {self.box} {self.score:.2f}>'


def _aspect(box):
    x1, y1, x2, y2 = box
    h = max(1, y2 - y1)
    return (x2 - x1) / h


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(1.0, union)


def _same_target(a, b, iou_th=0.80, area_lo=0.88, area_hi=1.14):
    """两个框是否指向同一个目标。

    IoU 高还不够——必须尺度也接近。否则"半块牌"和"整块牌"会被判成同一个目标，
    丢掉那个框得完整的候选。
    """
    if _iou(a, b) < iou_th:
        return False
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    r = area_a / area_b
    return area_lo <= r <= area_hi


def _order_quad(pts):
    """四个点排成 左上、右上、右下、左下。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _quad_box(quad):
    q = np.asarray(quad).reshape(-1, 2)
    return (int(q[:, 0].min()), int(q[:, 1].min()),
            int(q[:, 0].max()), int(q[:, 1].max()))


# ==================== HSV 兜底提案器 ====================
def _color_mask(hsv, name):
    lo, hi = HSV_RANGES[name]
    return cv2.inRange(hsv, np.array(lo), np.array(hi))


def hsv_candidates(bgr, max_boxes=DETECT_MAX):
    """三色掩码取并集 -> 闭运算连成整块 -> 轮廓 + 最小外接旋转矩形。

    只做候选，不做"是什么底色"的判定。
    """
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    mask = np.zeros((H, W), np.uint8)
    for name in HSV_RANGES:
        mask = cv2.bitwise_or(mask, _color_mask(hsv, name))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 60 or h < 18:
            continue
        if not (ASPECT_RANGE[0] <= w / max(1, h) <= ASPECT_RANGE[1]):
            continue
        if w * h < MIN_AREA_RATIO * H * W:
            continue
        # 最小外接旋转矩形：倾斜的车牌也能拿到四角点
        quad = None
        (rc, (rw, rh), ang) = cv2.minAreaRect(c)
        if min(rw, rh) > 8 and 1.8 <= max(rw, rh) / min(rw, rh) <= 6.5:
            quad = _order_quad(cv2.boxPoints((rc, (rw, rh), ang)))
        # 候选得分：面积越大、越接近标准宽高比越可信
        ar = w / max(1, h)
        ar_score = 1.0 - min(1.0, abs(ar - 3.2) / 3.2)
        area_score = min(1.0, (w * h) / (0.05 * H * W))
        out.append(Detection((x, y, x + w, y + h), quad,
                             score=0.35 + 0.35 * ar_score + 0.30 * area_score,
                             source='hsv'))

    out.sort(key=lambda d: d.area, reverse=True)
    out = out[:max_boxes]

    # 输入本身就是已裁剪的整牌图（宽高比 2.2~6）时，把整图也当成候选。
    # 否则渐变绿/边框处掩码断开，轮廓只框住牌的一部分，归一化后被压扁，字符全废。
    if 2.2 <= W / float(H) <= 6.0:
        out.insert(0, Detection((0, 0, W, H), score=0.60, source='hsv'))
    return out


# ==================== YOLO 提案器 ====================
class YoloBackend:
    """ultralytics 的薄封装。惰性 import：没装 ultralytics 时整个包仍可用。"""

    def __init__(self, ckpt, device='cpu', conf=DETECT_CONF, iou=DETECT_IOU):
        from ultralytics import YOLO  # 惰性导入

        self.model = YOLO(ckpt)
        self.device = device
        self.conf = conf
        self.iou = iou

    def __call__(self, bgr):
        # 直接传 BGR numpy，绕开 ultralytics 内部的 cv2.imread（中文路径会返回 None）
        res = self.model.predict(bgr, conf=self.conf, iou=self.iou,
                                 device=self.device, verbose=False)[0]
        out = []
        if res.boxes is None:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            out.append(Detection((x1, y1, x2, y2), score=float(c), source='yolo'))
        out.sort(key=lambda d: d.score, reverse=True)
        return out


# ==================== 组合检测器 ====================
class PlateDetector:
    """YOLO ∪ HSV。YOLO 权重缺失时自动退化为纯 HSV，不会崩。

    参数
    ----
    ckpt     : YOLO 权重路径；None 或文件不存在则只用 HSV
    use_yolo : 强制关闭 YOLO 的开关（消融实验用）
    """

    def __init__(self, ckpt=None, device='cpu', use_yolo=True,
                 conf=DETECT_CONF, iou=DETECT_IOU):
        self.yolo = None
        self.ckpt = ckpt
        self.device = device
        if use_yolo and ckpt and os.path.exists(ckpt):
            try:
                self.yolo = YoloBackend(ckpt, device=str(device), conf=conf, iou=iou)
            except Exception as exc:                      # pragma: no cover
                print(f'[warn] YOLO 加载失败，退化为 HSV 提案：{exc}')
                self.yolo = None

    @property
    def has_yolo(self):
        return self.yolo is not None

    def detect(self, bgr, max_boxes=DETECT_MAX):
        H, W = bgr.shape[:2]
        dets = []
        if self.yolo is not None:
            try:
                dets.extend(self.yolo(bgr))
            except Exception as exc:                      # pragma: no cover
                print(f'[warn] YOLO 推理失败，本次只用 HSV：{exc}')

        # HSV 只补充 YOLO 没覆盖的区域。
        # 判据不能只看 IoU：YOLO 在训练分布外的构图（车牌特写、超宽车牌）上
        # 常给出"只框住车牌一部分"的框——它的框是 HSV 框的真子集，IoU 却仍能到 0.58，
        # 按 0.55 一刀切会把唯一正确的 HSV 框删掉，最后拿半块牌去切字符。
        # 所以额外要求两者"尺度相近"才认为是同一个目标：面积比在 0.6~1.67 之外，
        # 说明一个是局部、一个是整体，必须都留给后面的端到端质量分去裁决。
        for d in hsv_candidates(bgr, max_boxes=max_boxes):
            if all(not _same_target(d.box, e.box) for e in dets):
                dets.append(d)

        # 过滤明显不合理的框
        keep = []
        for d in dets:
            x1, y1, x2, y2 = d.box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 16 or y2 - y1 < 8:
                continue
            if d.area < MIN_AREA_RATIO * W * H:
                continue
            if not (ASPECT_RANGE[0] * 0.7 <= _aspect(d.box) <= ASPECT_RANGE[1] * 1.3):
                continue
            d.box = (x1, y1, x2, y2)
            keep.append(d)

        keep.sort(key=lambda d: (d.score, d.area), reverse=True)
        return keep[:max_boxes]
