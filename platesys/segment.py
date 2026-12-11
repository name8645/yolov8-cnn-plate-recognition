# -*- coding: utf-8 -*-
"""车牌矫正、字符切分。

相比旧实现（legacy/plate_system/pipeline.py）的两处改动：

1. **新增透视矫正** `warp_plate`。旧流程直接把轴对齐框裁下来就切字符，
   车牌一歪（CCPD 的 tilt/rotate 子集、手持拍摄），字符列投影就糊成一片。
   现在用检测阶段拿到的四角点做单应变换，先把牌面摆正再切。
2. **字符切分逻辑保持原样**。它是被数据调过的（顶帽/黑帽极性、字符带取中位数、
   位数先验收敛），这里只做搬运，不动阈值——动一次就要重新扫一遍 300 张牌，
   收益不确定，风险确定。
"""
import cv2
import numpy as np

from .config import CHAR_CANVAS, EXPECTED_LEN

NORM_H = 48          # 归一化高度：字符切分在这个尺度上做，阈值与图幅无关
WARP_H = 96          # 透视矫正的输出高度（比 NORM_H 高，留细节给二值化）


# ==================== 矫正与裁剪 ====================
def warp_plate(bgr, quad=None, box=None):
    """把车牌摆正并裁出来。有 quad 走透视变换，否则退化为轴对齐裁剪。"""
    if quad is not None:
        q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        w = (np.linalg.norm(q[0] - q[1]) + np.linalg.norm(q[3] - q[2])) / 2
        h = (np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2])) / 2
        if h >= 12 and w / max(1.0, h) >= 1.2:
            out_h = int(np.clip(h, NORM_H, WARP_H))
            out_w = int(round(out_h * w / h))
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1],
                            [0, out_h - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(q, dst)
            return cv2.warpPerspective(bgr, M, (out_w, out_h),
                                       flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)
    if box is None:
        return bgr
    x1, y1, x2, y2 = box
    crop = bgr[max(0, y1):y2, max(0, x1):x2]
    return crop if crop.size else bgr


def normalize_plate(crop_bgr, target_h=NORM_H):
    """按高度归一化，让后面的投影阈值与图幅无关。"""
    h, w = crop_bgr.shape[:2]
    s = target_h / float(h)
    return cv2.resize(crop_bgr, (max(8, int(round(w * s))), target_h),
                      interpolation=cv2.INTER_CUBIC)


# ==================== 字符掩码 ====================
def char_mask(norm_bgr, color):
    """得到"白色=字符"的二值图。

    极性由底色决定：蓝牌白字用顶帽变换，绿牌/黄牌黑字用黑帽变换。
    不用灰度 + 全局 Otsu 的原因：绿牌背景是渐变绿，单一阈值会把半块背景判成字符
    （实测白像素占比 33%，字符实际只有约 15%）。黑帽/顶帽只对"比邻域暗/亮的小结构"
    响应，对背景渐变免疫。
    """
    gray = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2GRAY)
    dark_chars = color in ('green', 'yellow')

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    hat = cv2.morphologyEx(gray,
                           cv2.MORPH_BLACKHAT if dark_chars else cv2.MORPH_TOPHAT,
                           kernel)
    _, mask = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if mask.mean() / 255.0 > 0.45:          # 极性反了的兜底
        mask = 255 - mask

    # 去掉横贯牌面的长横线（车牌上下浅色边框）。不去掉的话行投影会把字符带撑到边框，
    # 切出的字被纵向拉长，宽高比从 0.5 掉到 0.375，字符模型直接认错（0→3、E→F、8→9）。
    W = mask.shape[1]
    kw = max(15, W // 2)
    lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    if lines.any():
        mask = cv2.subtract(mask, lines)
    return mask


# ==================== 投影切分 ====================
def _runs_from_projection(cols, th):
    runs, start = [], None
    for i, v in enumerate(cols):
        if v >= th:
            if start is None:
                start = i
        elif start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(cols)])
    return runs


def _split_wide(runs, cols, max_width, valley=0.45):
    """把过宽的区间按列投影的"谷底"拆开（处理字符粘连）。

    判据用块内峰值：谷底必须明显低于峰值，避免把汉字笔画中间的凹槽
    （如"苏"的草字头下）误当分界。实测放宽到中位数 0.6 会过拆，总数反而更少。
    """
    changed = True
    while changed:
        changed = False
        for i, (a, b) in enumerate(runs):
            if b - a <= max_width:
                continue
            lo, hi = a + int(0.30 * (b - a)), a + int(0.70 * (b - a))
            if hi - lo < 2:
                continue
            k = int(np.argmin(cols[lo:hi])) + lo
            peak = float(cols[a:b].max())
            if peak > 0 and cols[k] <= valley * peak:
                runs = runs[:i] + [[a, k], [k, b]] + runs[i + 1:]
                changed = True
                break
    return runs


def _main_run(profile, th):
    """profile 中最长的连续高值区间。用于跳过上下边框留下的孤立亮带。"""
    best, start = (0, 0), None
    for i, v in enumerate(profile):
        if v >= th:
            if start is None:
                start = i
        elif start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    if start is not None and len(profile) - start > best[1] - best[0]:
        best = (start, len(profile))
    return best


def _merge_closest(runs, max_width):
    """合并间隔最小的一对相邻区间（修复被切碎的汉字，如"川"的三竖）。"""
    if len(runs) < 2:
        return None
    gap, idx = None, -1
    for i in range(len(runs) - 1):
        g = runs[i + 1][0] - runs[i][1]
        if gap is None or g < gap:
            gap, idx = g, i
    if idx < 0 or (runs[idx + 1][1] - runs[idx][0]) > max_width:
        return None
    return runs[:idx] + [[runs[idx][0], runs[idx + 1][1]]] + runs[idx + 2:]


def segment_chars(norm_bgr, color, expected=None):
    """垂直投影切字符，返回 ([(x1,y1,x2,y2), ...], (band_top, band_bottom))。

    1. 字符带不用"整行投影取阈值"：车牌上下边框会留下贯穿亮线（实测某行覆盖 73% 宽度），
       一旦按阈值取带子，切出的字被纵向拉长、宽高比失真。改成每个字符列切片各取
       "纵向最长连续段"，再取中位数当字符带，能抗单个字异常。
    2. 底色给了位数先验（蓝黄 7、绿 8），用它收敛：多了先合并被切碎的汉字，
       仍多则丢最窄的；少了按列投影谷底拆最宽的块。
    """
    mask = char_mask(norm_bgr, color)
    H, W = mask.shape
    ws = (mask > 0).astype(np.uint8)

    cols = ws.sum(axis=0)
    col_th = max(2, int(0.12 * H))
    runs = _runs_from_projection(cols, col_th)

    # 位数不足时逐级放宽列投影阈值。原因：黑帽/顶帽对**细横线**响应弱，
    # "T"这类字符二值化后只有竖线够强，横线投影值可能只有 3（阈值 5），
    # 于是区间只剩竖线那 2 个像素，被下面的最小宽度过滤掉。
    # 实测 sample_04_鄂EBQGQQT：绿牌 8 位只切出 7 位，末位 T 整个消失。
    #
    # 判据必须用"过宽度过滤后的**有效**区间数"，不能用原始区间数：
    # 该图 th=5 时原始区间有 9 个（汉字被切碎成两半，凑数），
    # 但真正可用的只有 7 个，按原始数判断会误以为够了、不触发放宽。
    lo_w, hi_w = 0.030 * W, 0.30 * W

    def _n_valid(rs):
        return sum(1 for a, b in rs if lo_w <= (b - a) <= hi_w)

    if expected and _n_valid(runs) < expected:
        for k in (0.08, 0.06):
            alt = _runs_from_projection(cols, max(2, int(k * H)))
            if _n_valid(alt) >= expected:
                runs = alt
                break

    if expected:
        max_w_split = max(0.10 * W, 0.78 * (W / expected))
    else:
        max_w_split = 0.18 * W
    runs = _split_wide(runs, cols, max_width=max_w_split)

    def slice_span(a, b):
        prof = ws[:, a:b].sum(axis=1)
        if prof.max() == 0:
            return None
        return _main_run(prof, max(1, int(0.20 * prof.max())))

    pieces = []
    for a, b in runs:
        if (b - a) < 0.030 * W or (b - a) > 0.30 * W:
            continue
        span = slice_span(a, b)
        if span and (span[1] - span[0]) > 0:
            pieces.append([a, span[0], b, span[1]])
    if not pieces:
        return [], (0, H)

    tops = sorted(p[1] for p in pieces)
    bots = sorted(p[3] for p in pieces)
    y0, y1 = tops[len(tops) // 2], bots[len(bots) // 2]
    band_h = max(1, y1 - y0)

    # 高度过滤：太矮的多半是上下边框残留的碎片。但**不能一丢了之**——
    # 汉字（尤其是首字省份）笔画上下常有断开，"晋""川""京"这类字的最长连续段
    # 可能只有字符带的一半高，按 0.55 一刀切会把整位省份切没，7 位直接变 6 位。
    # 实测 sample_02_晋BBCRB5：晋字 span 高 15 / 带高 30 = 0.50，被丢弃后输出 BBCRB5。
    kept = [p for p in pieces if (p[3] - p[1]) >= 0.55 * band_h]
    if expected and len(kept) < expected:
        dropped = sorted((p for p in pieces if (p[3] - p[1]) < 0.55 * band_h),
                         key=lambda p: p[3] - p[1], reverse=True)
        if dropped:
            need = expected - len(kept)
            kept = sorted(kept + dropped[:need], key=lambda p: p[0])
    boxes = kept or pieces

    if expected:
        while len(boxes) > expected:
            merged = _merge_closest([[b[0], b[2]] for b in boxes], max_w_split)
            if merged is not None:
                boxes = [[a, y0, b, y1] for a, b in merged]
                continue
            narrow = min(range(len(boxes)), key=lambda i: boxes[i][2] - boxes[i][0])
            boxes.pop(narrow)

        min_side = max(8, int(0.045 * W))
        while len(boxes) < expected:
            done = False
            for i in sorted(range(len(boxes)),
                            key=lambda j: boxes[j][2] - boxes[j][0], reverse=True):
                a, b = boxes[i][0], boxes[i][2]
                if (b - a) < 2 * min_side:
                    continue
                lo, hi = a + int(0.30 * (b - a)), a + int(0.70 * (b - a))
                if hi - lo < 2:
                    continue
                k = int(np.argmin(cols[lo:hi])) + lo
                if not (a + min_side <= k <= b - min_side):
                    continue
                boxes = boxes[:i] + [[a, y0, k, y1], [k, y0, b, y1]] + boxes[i + 1:]
                done = True
                break
            if not done:
                break

    boxes = [[b[0], y0, b[2], y1] for b in boxes]
    return [tuple(b) for b in boxes], (y0, y1)


def char_to_canvas(mask, box, band):
    """裁出单个字符，居中放到正方形黑底上，缩放到 25x25。

    ⚠️ 垂直方向必须用**字符带**（整条牌高）而不是像素级 bbox。
    训练集 data/character 里的 20x20 图就是这个构图——字符约占画布高度 60%，上下留白。
    改成紧致 bbox 会让字符撑满画布，模型直接认错（实测 0→3、E→F、8→9）。
    """
    a, _, b, _ = box
    y0, y1 = band
    sub = mask[y0:y1, a:b]
    h, w = sub.shape
    m = max(h, w, 1)
    canvas = np.zeros((m, m), np.uint8)
    oy, ox = (m - h) // 2, (m - w) // 2
    canvas[oy:oy + h, ox:ox + w] = sub
    return cv2.resize(canvas, (CHAR_CANVAS, CHAR_CANVAS), interpolation=cv2.INTER_AREA)


def expected_len(color):
    return EXPECTED_LEN.get(color)
