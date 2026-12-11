# -*- coding: utf-8 -*-
"""端到端流程：检测 -> 底色 -> 切分 -> 识别 -> 候选重排序。

三个流程设计点：

① **候选不止一个**。检测器给 N 个候选（YOLO 框 + HSV 框），旧流程只取
   "面积^0.5 × 底色置信度"最高的那个，结果整车图上经常选中车身反光块。
   现在对前 RERANK_TOP 个候选**各跑一遍完整流程**，用端到端质量分排序：
       质量分 = sqrt(检测分) × (0.35+0.65×底色置信度) × 位数符合因子 × (0.3+0.7×字符平均置信度)
   字符 CNN 很小（128 维特征、0.1M 参数），多跑两个候选的开销可以忽略。

② **底色是输入条件，不是附加标签**。它决定字符极性和位数先验，
   位数先验又反过来参与分割收敛和候选排序。

③ **透视矫正前置**。检测阶段拿到的四角点先做单应变换摆正牌面，再切字符。
"""
import time

import cv2
import numpy as np
import torch

from .color import ColorClassifier
from .config import (CHAR_CKPT, COLOR_CKPT, COLOR_DESC, DETECT_CKPT,
                     EXPECTED_LEN, LOW_COLOR_CONF, RERANK_TOP)
from .detect import PlateDetector
from .io_utils import imread, imwrite
from .recognize import CharRecognizer
from .segment import (char_mask, char_to_canvas, normalize_plate,
                      segment_chars, warp_plate)


class Result:
    """单张图的识别结果。字段稳定，可直接 json.dumps(res.to_dict())。"""

    __slots__ = ('image', 'plate_no', 'color', 'color_conf', 'color_probs',
                 'plate_type', 'chars', 'n_chars', 'expected_len', 'len_ok',
                 'box', 'detector', 'quality', 'warnings', 'elapsed_ms', 'error',
                 '_debug')

    def __init__(self, image):
        self.image = image
        self.plate_no = ''
        self.color = None
        self.color_conf = 0.0
        self.color_probs = {}
        self.plate_type = ''
        self.chars = []
        self.n_chars = 0
        self.expected_len = None
        self.len_ok = None
        self.box = None
        self.detector = None
        self.quality = 0.0
        self.warnings = []
        self.elapsed_ms = 0.0
        self.error = None
        self._debug = None

    def to_dict(self):
        return {k: getattr(self, k) for k in self.__slots__ if not k.startswith('_')}


def _quality(det_score, color_conf, n_chars, expected, char_confs):
    """端到端候选质量分。没有真值时，这是唯一能自动排序的代理指标。"""
    if expected:
        len_factor = 1.0 if n_chars == expected else min(n_chars, expected) / max(1, expected)
        len_factor = max(0.25, len_factor)
    else:
        len_factor = 0.8
    char_factor = float(np.mean(char_confs)) if char_confs else 0.0
    return (max(det_score, 1e-3) ** 0.5) * (0.35 + 0.65 * color_conf) \
        * len_factor * (0.30 + 0.70 * char_factor)


class PlatePipeline:
    """统一推理入口。

    参数
    ----
    device     : 'cpu' / 'cuda' / None(自动)
    use_yolo   : 是否启用 YOLO 检测（False 则纯 HSV，用于消融对比）
    use_rectify: 是否用四角点做透视矫正
    use_prior  : 是否启用"第 1 位必须是省份简称"的位置先验
    """

    def __init__(self, device=None, use_yolo=True, use_rectify=True, use_prior=True,
                 color_ckpt=COLOR_CKPT, char_ckpt=CHAR_CKPT, detect_ckpt=DETECT_CKPT):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.use_rectify = use_rectify

        self.detector = PlateDetector(detect_ckpt, device=self.device, use_yolo=use_yolo)
        self.color = ColorClassifier(color_ckpt, device=self.device)
        self.char = CharRecognizer(char_ckpt, device=self.device, use_prior=use_prior)

    # ---------------- 状态自检 ----------------
    def status(self):
        return {
            'device': str(self.device),
            'yolo': 'on' if self.detector.has_yolo else 'off(hsv only)',
            'color_net': 'ok' if self.color.ready else 'missing(hsv rule)',
            'char_net': 'ok' if self.char.ready else 'missing',
            'rectify': self.use_rectify,
        }

    # ---------------- 单个候选的完整分析 ----------------
    def _analyze(self, bgr, det):
        crop = warp_plate(bgr, det.quad if self.use_rectify else None, det.box)
        if crop is None or crop.size == 0:
            return None
        color, color_conf, probs = self.color.predict(crop)
        expected = EXPECTED_LEN.get(color)

        norm = normalize_plate(crop)
        mask = char_mask(norm, color)
        boxes, band = segment_chars(norm, color, expected=expected)
        canvases = [char_to_canvas(mask, b, band) for b in boxes]
        pairs = self.char.recognize(canvases, color=color)

        return {
            'det': det, 'crop': crop, 'color': color, 'color_conf': color_conf,
            'probs': probs, 'expected': expected, 'boxes': boxes, 'band': band,
            'canvases': canvases, 'pairs': pairs,
            'quality': _quality(det.score, color_conf, len(pairs), expected,
                                [c for _, c in pairs]),
        }

    # ---------------- 对外接口 ----------------
    def run_bgr(self, bgr, name='<array>'):
        t0 = time.time()
        res = Result(name)
        if bgr is None or bgr.size == 0:
            res.error = '无法读取图片'
            return res

        dets = self.detector.detect(bgr)
        if not dets:
            res.warnings.append('未定位到车牌区域')
            res.elapsed_ms = (time.time() - t0) * 1000
            return res

        cands = []
        for det in dets[:RERANK_TOP]:
            a = self._analyze(bgr, det)
            if a is not None:
                cands.append(a)
        if not cands:
            res.warnings.append('候选框裁剪失败')
            res.elapsed_ms = (time.time() - t0) * 1000
            return res

        best = max(cands, key=lambda c: c['quality'])
        pairs = best['pairs']

        res.box = best['det'].box
        res.detector = best['det'].source
        res.color = best['color']
        res.color_conf = round(best['color_conf'], 4)
        res.color_probs = best['probs']
        res.plate_type = COLOR_DESC.get(best['color'], best['color'])
        res.expected_len = best['expected']
        res.chars = [{'char': c, 'conf': round(p, 4)} for c, p in pairs]
        res.plate_no = ''.join(c for c, _ in pairs)
        res.n_chars = len(pairs)
        res.len_ok = (res.n_chars == best['expected']) if best['expected'] else None
        res.quality = round(best['quality'], 4)

        if best['expected'] and res.n_chars != best['expected']:
            res.warnings.append(
                f'字符数 {res.n_chars} 与底色先验 {best["expected"]} 不符，结果可能不可靠')
        if res.color_conf < LOW_COLOR_CONF:
            res.warnings.append(f'底色置信度偏低（{res.color_conf:.2f}），极性判断可能出错')
        low = self.char.low_conf_count(pairs)
        if low:
            res.warnings.append(f'{low} 个字符置信度低于 0.5')
        if res.detector == 'hsv' and self.detector.has_yolo:
            res.warnings.append('该结果来自 HSV 候选：YOLO 候选的端到端质量分更低（常见于车牌特写）')

        res.elapsed_ms = (time.time() - t0) * 1000
        res._debug = best  # 供 save_debug 使用，不进 to_dict
        return res

    def run(self, path):
        res = self.run_bgr(imread(path), name=path)
        if res.error is None and res.plate_no == '' and not res.warnings:
            res.warnings.append('未识别出字符')
        return res

    # ---------------- 可视化 ----------------
    def save_debug(self, path, res, out_dir):
        """把定位框、矫正后的牌面、字符条写到 out_dir。"""
        import os
        bgr = imread(path)
        if bgr is None:
            return
        vis = bgr.copy()
        if res.box:
            x1, y1, x2, y2 = res.box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, res.plate_no or '?', (x1, max(12, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        stem = os.path.splitext(os.path.basename(path))[0]
        imwrite(os.path.join(out_dir, f'{stem}_box.jpg'), vis)
        best = getattr(res, '_debug', None)
        if best is not None:
            imwrite(os.path.join(out_dir, f'{stem}_crop.jpg'), best['crop'])
            canv = best['canvases']
            strip = (np.hstack([cv2.cvtColor(cv2.resize(c, (40, 40)), cv2.COLOR_GRAY2BGR)
                                for c in canv]) if canv
                     else np.zeros((40, 40, 3), np.uint8))
            imwrite(os.path.join(out_dir, f'{stem}_chars.jpg'), strip)
